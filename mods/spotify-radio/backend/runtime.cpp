// SPDX-License-Identifier: GPL-3.0-or-later
#include "spotify_radio.h"
#include "artwork.h"
#include "controller.h"
#include "pipewire_audio.h"
#include "queue.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

namespace {
std::atomic<bool> claimed{};
void text(char *out, size_t size, const std::string& source) {
    if (!out || !size) return;
    size_t n=std::min(size-1,source.size());
    // Do not split a multibyte UTF-8 sequence at the fixed ABI buffer boundary.
    if (n<source.size()) while (n && (static_cast<unsigned char>(source[n])&0xc0)==0x80) --n;
    std::memcpy(out,source.data(),n); out[n]=0;
}
}
struct sr_runtime {
    radio::AudioConfig config;
    sr_output output;
    radio::Artwork artwork;
    radio::Queue<sr_state,128> states;
    struct Command { uint32_t value; uint64_t at; };
    radio::Queue<Command,32> commands;
    std::mutex mutex, waitMutex;
    std::condition_variable wake;
    sr_info info{};
    std::atomic<bool> stop{};
    std::atomic<bool> emergencyMute{true};
    std::atomic<bool> hostPaused{};
    std::thread worker;
    explicit sr_runtime(radio::AudioConfig c, sr_output out) : config(std::move(c)), output(out) {
        info.size=sizeof info; info.abi=SR_ABI;
        worker=std::thread([this] { run(); });
    }
    ~sr_runtime() { stop.store(true); wake.notify_all(); if (worker.joinable()) worker.join(); }
    void publishInfo(const radio::Track& track, const radio::AudioStats& audio, const std::string& status) {
        std::lock_guard lock(mutex);
        text(info.title,sizeof info.title,track.title); text(info.artist,sizeof info.artist,track.artist);
        text(info.status,sizeof info.status,status);
        artwork.request(track.id + "\n" + track.title + "\n" + track.artist,
            track.title.empty() && track.artist.empty() ? "" : track.artwork);
        info.artwork_revision=artwork.revision();
        info.playing=track.status=="Playing"; info.routed_streams=audio.routed;
        info.captured_frames=audio.captured; info.rendered_frames=audio.rendered;
        info.underruns=audio.underruns; info.overruns=audio.overruns;
    }
    void run() noexcept {
        using namespace radio;
        std::unique_ptr<Mpris> media;
        std::unique_ptr<PipeWireAudio> audio;
        sr_state state{};
        Track track;
        AudioStats audioStats;
        PlaybackPolicy policy;
        std::string player, owner, status="Waiting for validated game state";
        uint32_t pid{};
        uint64_t nextRead{}, retryAt{};
        try {
            while (!stop.load()) {
                sr_state next;
                while (states.pop(next)) state=next;
                auto effective=state;
                if (hostPaused.load()) effective.flags|=SR_PAUSED;
                const auto now=monotonicNs();
                try {
                    if (now>=retryAt && fresh(state,now)) {
                        if (!media) media=std::make_unique<Mpris>();
                        if (media->changed() || now>=nextRead || policy.pending()) {
                            nextRead=now+1000000000ull;
                            auto names=media->players();
                            std::string selected;
                            if (names.size()==1) selected=names.front();
                            if (selected.empty()) {
                                audio.reset(); audioStats={}; track={}; owner.clear(); player.clear(); policy.reset();
                                status=names.size()>1 ? "Multiple Spotify players: close extra sessions" : "Waiting for Spotify desktop";
                            } else {
                                auto newOwner=media->owner(selected);
                                if (newOwner!=owner) {
                                    audio.reset(); audioStats={}; policy.reset();
                                    owner=std::move(newOwner); player=selected; pid=media->pid(owner);
                                }
                                track=media->read(owner);
                            }
                        }
                        if (!owner.empty()) {
                            if (!audio) audio=std::make_unique<PipeWireAudio>(config,output,&emergencyMute,&hostPaused);
                            audio->update(mixState(effective,now));
                            audioStats=audio->service(pid);
                            status=audioStats.status;
                            Command queued;
                            // One bounded transport transaction per cycle; never hold shutdown
                            // behind an entire queue of synchronous D-Bus calls.
                            if (commands.pop(queued)) {
                                const auto command=queued.value;
                                const auto f=effective.flags;
                                if (!(f&SR_FOCUSED) || !(f&SR_SELECTED) || !(f&SR_POWERED) || (f&SR_PAUSED) || now<queued.at || now-queued.at>250000000ull) continue;
                                std::string method;
                                if (command==SR_NEXT && (f&SR_WHEEL)) method="Next";
                                if (command==SR_PREVIOUS && (f&SR_WHEEL)) method="Previous";
                                if (command==SR_TOGGLE) method=track.status=="Playing" ? "Pause" : "Play";
                                if (!method.empty()) {
                                    policy.userAction(); media->command(owner,method); track=media->read(owner);
                                }
                            }
                            policy.observe(track,now);
                            const auto method=policy.update(effective,now,owner,track,true);
                            if (!method.empty() && media->command(owner,method)) {
                                policy.sent(method,now,track);
                                track=media->read(owner);
                                policy.observe(track,monotonicNs());
                                nextRead=0;
                            }
                        } else commands.discard();
                    } else {
                        commands.discard();
                        if (audio) audio->update(mixState(effective,now));
                        if (!fresh(state,now)) status="Waiting for fresh game state; radio muted";
                    }
                } catch (const std::exception& error) {
                    // Destruction restores routes; retry without owning a previous
                    // session's pause or sending commands to a replacement player.
                    audio.reset(); media.reset(); audioStats={}; track={}; policy.reset(); owner.clear();
                    status=error.what(); retryAt=now+2000000000ull; nextRead=0;
                }
                publishInfo(track,audioStats,status);
                std::unique_lock lock(waitMutex);
                wake.wait_for(lock,std::chrono::milliseconds(20),[this]{return stop.load();});
            }
        } catch (...) {
            // Allocation failure must not escape a thread entry or a C ABI.
        }
        audio.reset();
    }
};
#define SR_EXPORT extern "C" __attribute__((visibility("default")))
SR_EXPORT sr_runtime *spotify_radio_create(const char *data,const sr_output *output,char *error,uint32_t size) {
    if (error && size) error[0]=0;
    if (!data || !*data) { text(error,size,"Data directory is required"); return nullptr; }
    if (!output || !output->write || !output->flush) { text(error,size,"Game audio output is required"); return nullptr; }
    bool expected=false;
    if (!claimed.compare_exchange_strong(expected,true)) { text(error,size,"Spotify Radio is already active in this process"); return nullptr; }
    try {
        radio::AudioConfig config; config.dataDir=data;
        std::filesystem::create_directories(config.dataDir);
        return new sr_runtime(std::move(config),*output);
    } catch (const std::exception& e) { text(error,size,e.what()); }
      catch (...) { text(error,size,"Cannot create Spotify Radio runtime"); }
    claimed.store(false); return nullptr;
}
SR_EXPORT uint64_t spotify_radio_now() { return radio::monotonicNs(); }
SR_EXPORT void spotify_radio_set_pause(sr_runtime *runtime,int32_t paused) {
    if (runtime && runtime->hostPaused.exchange(paused!=0)!=(paused!=0) && paused)
        runtime->output.flush(runtime->output.context);
}
SR_EXPORT int32_t spotify_radio_publish(sr_runtime *runtime,const sr_state *state) {
    if (!runtime || !state || state->size<sizeof(sr_state) || state->abi!=SR_ABI) return -1;
    auto finite=[](sr_vec3 p) { return std::isfinite(p.x)&&std::isfinite(p.y)&&std::isfinite(p.z); };
    if (!finite(state->source)||!finite(state->listener)||!finite(state->camera)||!finite(state->camera_right)||
        !std::isfinite(state->receiver_volume)||state->receiver_volume<0||state->receiver_volume>1 || !std::isfinite(state->radio_volume)||state->radio_volume<0||state->radio_volume>1) return -1;
    const bool mute=!(state->flags&SR_VALID) || !(state->flags&SR_POWERED) || (state->flags&SR_PAUSED) || state->radio_volume==0;
    if (mute && !runtime->emergencyMute.exchange(true)) runtime->output.flush(runtime->output.context);
    if (!runtime->states.push(*state)) return -2;
    if (!mute) runtime->emergencyMute.store(false);
    return 0;
}
SR_EXPORT int32_t spotify_radio_command(sr_runtime *runtime,uint32_t command) {
    if (!runtime || command<SR_NEXT || command>SR_TOGGLE) return -1;
    return runtime->commands.push({command,radio::monotonicNs()}) ? 0 : -2;
}
SR_EXPORT int32_t spotify_radio_info(sr_runtime *runtime,sr_info *info) {
    if (!runtime || !info || info->size<sizeof(sr_info) || info->abi!=SR_ABI) return -1;
    try {
        std::unique_lock lock(runtime->mutex,std::try_to_lock);
        if (!lock.owns_lock()) return -2;
        *info=runtime->info; return 0;
    } catch (...) { return -1; }
}
SR_EXPORT size_t spotify_radio_artwork(sr_runtime *runtime,uint64_t revision,unsigned char *bytes,size_t capacity) {
    if (!runtime) return 0;
    try { return runtime->artwork.copy(revision,bytes,capacity); } catch (...) { return 0; }
}
SR_EXPORT void spotify_radio_destroy(sr_runtime *runtime) {
    if (runtime) { delete runtime; claimed.store(false); }
}
