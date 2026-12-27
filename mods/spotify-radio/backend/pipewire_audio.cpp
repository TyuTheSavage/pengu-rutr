// SPDX-License-Identifier: GPL-3.0-or-later
#include "pipewire_audio.h"
#include "queue.h"
#include "SpatialProcessor.h"
#include <pipewire/pipewire.h>
#include <pipewire/extensions/metadata.h>
#include <spa/param/audio/format-utils.h>
#include <spa/param/props.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <unistd.h>
#include <fcntl.h>
#include <sys/file.h>
#include <iomanip>
#include <sstream>
#include <vector>
#include <utility>

namespace radio {
namespace {
constexpr uint32_t rate = 48000;
struct VolumeLimits {
    float min{}, max{};
    bool operator==(const VolumeLimits&) const = default;
    bool valid() const { return std::isfinite(min) && std::isfinite(max) && min>=0 && min<=max && max<=10; }
};
constexpr VolumeLimits unity{1,1};
uint32_t integer(const std::string& s) {
    uint32_t value{}; const auto r = std::from_chars(s.data(), s.data()+s.size(), value);
    return r.ec == std::errc{} && r.ptr == s.data()+s.size() ? value : 0;
}
bool descendant(uint32_t child, uint32_t parent) {
    if (!child || !parent) return false;
    for (unsigned i=0; child > 1 && i<32; ++i) {
        if (child == parent) return true;
        std::ifstream status("/proc/" + std::to_string(child) + "/status");
        std::string line; uint32_t next{};
        while (std::getline(status, line)) if (line.starts_with("PPid:")) {
            const auto at = line.find_first_of("0123456789");
            if (at != line.npos) next = integer(line.substr(at));
            break;
        }
        if (next == child) return false;
        child = next;
    }
    return false;
}
struct Sandbox {
    std::string app, instance;
    bool operator==(const Sandbox& other) const {
        return !app.empty() && app==other.app &&
            (instance.empty() || other.instance.empty() || instance==other.instance);
    }
};
Sandbox sandbox(uint32_t pid) {
    std::ifstream info("/proc/" + std::to_string(pid) + "/root/.flatpak-info");
    Sandbox found; std::string line, group;
    while (std::getline(info, line)) {
        if (line.starts_with('[')) group=line;
        else if (group=="[Application]" && line.starts_with("name=")) found.app=line.substr(5);
        else if (group=="[Instance]" && line.starts_with("instance-id=")) found.instance=line.substr(12);
    }
    return found;
}
struct LoopLock {
    pw_thread_loop *loop;
    explicit LoopLock(pw_thread_loop *p) : loop(p) { pw_thread_loop_lock(loop); }
    ~LoopLock() { pw_thread_loop_unlock(loop); }
};
}
struct PipeWireAudio::Impl {
    AudioConfig config;
    pw_thread_loop *loop{};
    pw_context *context{};
    pw_core *core{};
    pw_registry *registry{};
    pw_metadata *metadata{};
    uint32_t metadataId{PW_ID_ANY};
    pw_stream *capture{};
    sr_output output;
    spa_hook coreListener{}, registryListener{}, metadataListener{}, captureListener{};
    bool started{}, failed{}, recovered{}, graphChanged{true};
    uint32_t cookie{};
    struct JournalLock {
        int fd{-1};
        ~JournalLock() { if (fd>=0) close(fd); }
    } journalLock;
    std::string failure, sinkName;
    int syncSequence{};
    bool synchronized{};
    struct Value { std::string type, text; };
    struct Node {
        pw_node *proxy{};
        spa_hook listener{};
        pw_thread_loop *loop{};
        Impl *owner{};
        std::map<std::string,std::string> props;
        std::optional<VolumeLimits> limits;
        ~Node() { if (proxy) { spa_hook_remove(&listener); pw_proxy_destroy(reinterpret_cast<pw_proxy*>(proxy)); } }
    };
    struct Client {
        pw_client *proxy{};
        spa_hook listener{};
        uint32_t pid{};
        Sandbox sandbox;
        ~Client() { if (proxy) { spa_hook_remove(&listener); pw_proxy_destroy(reinterpret_cast<pw_proxy*>(proxy)); } }
    };
    struct Route {
        std::string serial, target;
        std::optional<Value> original;
        bool confirmed{}, abandoned{}, legacyOverride{};
        std::optional<VolumeLimits> volume;
        bool volumeConfirmed{};
    };
    std::map<uint32_t,std::unique_ptr<Node>> nodes;
    std::map<uint32_t,std::unique_ptr<Client>> clients;
    std::map<uint32_t,std::optional<Value>> targets;
    std::map<uint32_t,Route> routes;
    struct Port { uint32_t node{}; std::string serial; };
    struct Link {
        uint32_t output{}, input{}, outputPort{}, inputPort{};
        std::string passive, async;
    };
    struct CaptureLink {
        std::string source, destination, outputPort, inputPort, target, passive, async;
    };
    std::map<uint32_t,Port> ports;
    std::map<uint32_t,Link> links;
    std::set<uint32_t> pendingRemovals, legacyTargets;
    std::vector<CaptureLink> captures;
    Queue<MixState,128> states;
    MixState current;
    spotify_radio::SpatialProcessor dsp;
    std::array<short,8192*2> input{}, processed{};
    std::array<float,8192*2> samples{};
    std::atomic<uint64_t> captured{}, rendered{}, underruns{}, overruns{};
    static_assert(std::atomic<uint64_t>::is_always_lock_free);
    std::atomic<bool> routeReady{false};
    std::atomic<bool> streamError{false};
    std::atomic<bool> hardMute{true};
    const std::atomic<bool> *emergencyMute{}, *hostPaused{};
    std::pair<uint32_t,Sandbox> player{};

    explicit Impl(const AudioConfig& c, sr_output out, const std::atomic<bool> *mute, const std::atomic<bool> *paused) : config(c), output(out), dsp(c.spatial, rate), emergencyMute(mute), hostPaused(paused) {
        static std::once_flag init;
        std::call_once(init, [] { pw_init(nullptr, nullptr); });
        static std::atomic<uint32_t> instance{};
        sinkName = "spotify-radio.silent." + std::to_string(getpid()) + "." + std::to_string(instance++);
    }
    ~Impl() {
        if (started) {
            { LoopLock lock(loop);
              try { restore(); roundtrip(); waitRestored(); }
              catch (const std::exception& e) { std::fprintf(stderr,"Spotify Radio: audio restoration failed: %s\n",e.what()); }
            }
            pw_thread_loop_stop(loop);
        }
        if (capture) pw_stream_destroy(capture);
        output.flush(output.context);
        nodes.clear();
        clients.clear();
        if (metadata) { spa_hook_remove(&metadataListener); pw_proxy_destroy(reinterpret_cast<pw_proxy*>(metadata)); }
        if (registry) { spa_hook_remove(&registryListener); pw_proxy_destroy(reinterpret_cast<pw_proxy*>(registry)); }
        if (core) { spa_hook_remove(&coreListener); pw_core_disconnect(core); }
        if (context) pw_context_destroy(context);
        if (loop) pw_thread_loop_destroy(loop);
    }
    void roundtrip() {
        if (!core || failed) return;
        synchronized = false;
        syncSequence = pw_core_sync(core, PW_ID_CORE, 0);
        timespec deadline{}; pw_thread_loop_get_time(loop, &deadline, 1000000000);
        while (!synchronized && !failed)
            if (pw_thread_loop_timed_wait_full(loop, &deadline) < 0) break;
    }
    static void coreInfo(void *data, const pw_core_info *info) {
        static_cast<Impl*>(data)->cookie=info->cookie;
    }
    static void coreDone(void *data, uint32_t id, int seq) {
        auto& self = *static_cast<Impl*>(data);
        if (id == PW_ID_CORE && seq == self.syncSequence) { self.synchronized = true; pw_thread_loop_signal(self.loop, false); }
    }
    static void coreError(void *data, uint32_t, int, int, const char *) {
        auto& self = *static_cast<Impl*>(data);
        self.failed = true; self.failure = "PipeWire connection or graph operation failed";
        self.routeReady.store(false); pw_thread_loop_signal(self.loop, false);
    }
    static void nodeInfo(void *data, const pw_node_info *info) {
        auto& node = *static_cast<Node*>(data);
        if (info->props) {
            node.owner->graphChanged=true;
            const spa_dict_item *item;
            spa_dict_for_each(item, info->props) node.props[item->key] = item->value;
        }
    }
    static void nodeParam(void *data, int, uint32_t id, uint32_t, uint32_t, const spa_pod *param) {
        auto& node=*static_cast<Node*>(data);
        if (id!=SPA_PARAM_Props || !param) return;
        const auto *params=spa_pod_find_prop(param,nullptr,SPA_PROP_params);
        if (!params || !spa_pod_is_struct(&params->value)) return;
        VolumeLimits limits; bool haveMin=false,haveMax=false;
        const char *key=nullptr; bool value=false;
        // SPA_POD_STRUCT_FOREACH, spelled out: in PipeWire 1.0's headers (Ubuntu 24.04) the macro
        // assigns a void* to the iterator, which C++ refuses.
        const void *body=SPA_POD_BODY_CONST(&params->value);
        const uint32_t size=SPA_POD_BODY_SIZE(&params->value);
        for (auto *item=static_cast<const spa_pod*>(body); spa_pod_is_inside(body,size,item);
             item=static_cast<const spa_pod*>(spa_pod_next(item))) {
            if (!value) { key=nullptr; spa_pod_get_string(item,&key); }
            else if (key && !std::strcmp(key,"channelmix.min-volume")) haveMin=spa_pod_get_float(item,&limits.min)==0;
            else if (key && !std::strcmp(key,"channelmix.max-volume")) haveMax=spa_pod_get_float(item,&limits.max)==0;
            value=!value;
        }
        node.limits=haveMin && haveMax && limits.valid() ? std::optional<VolumeLimits>{limits} : std::nullopt;
        pw_thread_loop_signal(node.loop,false);
    }
    static bool setLimits(Node& node, VolumeLimits limits) {
        uint8_t bytes[256]; spa_pod_builder b=SPA_POD_BUILDER_INIT(bytes,sizeof bytes);
        spa_pod_frame object,params;
        spa_pod_builder_push_object(&b,&object,SPA_TYPE_OBJECT_Props,SPA_PARAM_Props);
        spa_pod_builder_prop(&b,SPA_PROP_params,0);
        spa_pod_builder_push_struct(&b,&params);
        spa_pod_builder_string(&b,"channelmix.min-volume"); spa_pod_builder_float(&b,limits.min);
        spa_pod_builder_string(&b,"channelmix.max-volume"); spa_pod_builder_float(&b,limits.max);
        spa_pod_builder_pop(&b,&params);
        const auto *param=static_cast<const spa_pod*>(spa_pod_builder_pop(&b,&object));
        return pw_node_set_param(node.proxy,SPA_PARAM_Props,0,param)>=0;
    }
    void restoreVolume(uint32_t id, const Route& route) {
        const auto node=nodes.find(id);
        if (!route.volume || node==nodes.end() || node->second->props[PW_KEY_OBJECT_SERIAL]!=route.serial) return;
        if (node->second->limits==unity) setLimits(*node->second,*route.volume);
    }
    static void clientInfo(void *data, const pw_client_info *info) {
        if (!info->props) return;
        // Native PipeWire streams may omit application.process.id. The server
        // authenticates their owning client's PID; never infer it from a name.
        auto& client=*static_cast<Client*>(data);
        const auto prop=[&](const char* key) {const char* p=spa_dict_lookup(info->props,key);return std::string(p ? p : "");};
        client.pid=integer(prop(PW_KEY_SEC_PID));
        client.sandbox={prop("pipewire.access.portal.app_id"),prop("pipewire.access.portal.instance_id")};
    }
    static void global(void *data, uint32_t id, uint32_t, const char *type, uint32_t version, const spa_dict *props) {
        auto& self = *static_cast<Impl*>(data);
        // Non-realtime callbacks may allocate. Never let an exception cross C.
        try {
            if (!std::strcmp(type, PW_TYPE_INTERFACE_Node)) {
                auto node = std::make_unique<Node>();
                node->loop=self.loop; node->owner=&self;
                if (props) { const spa_dict_item *item; spa_dict_for_each(item, props) node->props[item->key] = item->value; }
                node->proxy = static_cast<pw_node*>(pw_registry_bind(self.registry,id,type,std::min(version,uint32_t(PW_VERSION_NODE)),0));
                if (!node->proxy) return;
                static const auto events = [] { pw_node_events e{}; e.version=PW_VERSION_NODE_EVENTS; e.info=nodeInfo; e.param=nodeParam; return e; }();
                pw_node_add_listener(node->proxy, &node->listener, &events, node.get());
                if (node->props[PW_KEY_MEDIA_CLASS]=="Stream/Output/Audio") {
                    uint32_t param=SPA_PARAM_Props;
                    pw_node_subscribe_params(node->proxy,&param,1);
                }
                self.nodes.emplace(id, std::move(node));
            } else if (!std::strcmp(type, PW_TYPE_INTERFACE_Client)) {
                auto client=std::make_unique<Client>();
                client->proxy=static_cast<pw_client*>(pw_registry_bind(self.registry,id,type,std::min(version,uint32_t(PW_VERSION_CLIENT)),0));
                if (!client->proxy) return;
                static const auto events=[] { pw_client_events e{}; e.version=PW_VERSION_CLIENT_EVENTS; e.info=clientInfo; return e; }();
                pw_client_add_listener(client->proxy,&client->listener,&events,client.get());
                self.clients.emplace(id,std::move(client));
            } else if (!std::strcmp(type, PW_TYPE_INTERFACE_Metadata) && props && !self.metadata) {
                const char *name = spa_dict_lookup(props, PW_KEY_METADATA_NAME);
                if (!name || std::strcmp(name,"default")) return;
                self.metadata = static_cast<pw_metadata*>(pw_registry_bind(self.registry,id,type,std::min(version,uint32_t(PW_VERSION_METADATA)),0));
                if (!self.metadata) return;
                self.metadataId = id;
                static const pw_metadata_events events{PW_VERSION_METADATA_EVENTS, metadataProperty};
                pw_metadata_add_listener(self.metadata, &self.metadataListener, &events, &self);
            } else if (!std::strcmp(type, PW_TYPE_INTERFACE_Port) && props) {
                const char *node=spa_dict_lookup(props,PW_KEY_NODE_ID), *serial=spa_dict_lookup(props,PW_KEY_OBJECT_SERIAL);
                if (node && serial) self.ports[id]={integer(node),serial};
            } else if (!std::strcmp(type, PW_TYPE_INTERFACE_Link) && props) {
                const auto prop=[&](const char* key) {const char* p=spa_dict_lookup(props,key);return std::string(p ? p : "");};
                self.links[id]={integer(prop(PW_KEY_LINK_OUTPUT_NODE)),integer(prop(PW_KEY_LINK_INPUT_NODE)),
                    integer(prop(PW_KEY_LINK_OUTPUT_PORT)),integer(prop(PW_KEY_LINK_INPUT_PORT)),prop(PW_KEY_LINK_PASSIVE),prop("link.async")};
                if (self.routes.contains(self.links[id].output)) self.routeReady.store(false);
            }
            self.graphChanged=true;
        } catch (...) { self.failed=true; self.routeReady.store(false); }
    }
    static void removed(void *data, uint32_t id) {
        auto& self = *static_cast<Impl*>(data);
        self.nodes.erase(id); self.clients.erase(id); self.targets.erase(id); self.routes.erase(id); self.links.erase(id);
        self.ports.erase(id); self.pendingRemovals.erase(id); self.legacyTargets.erase(id); self.graphChanged=true;
        pw_thread_loop_signal(self.loop,false);
        if (id == self.metadataId) {
            self.failed = true; self.routeReady.store(false);
        }
    }
    static int metadataProperty(void *data, uint32_t id, const char *key, const char *type, const char *value) {
        auto& self = *static_cast<Impl*>(data);
        try {
            self.graphChanged=true;
            if (!key || !std::strcmp(key,"target.node")) {
                if (value && key) self.legacyTargets.insert(id); else self.legacyTargets.erase(id);
            }
            if (!key || !std::strcmp(key,"target.object")) {
                self.targets[id] = value ? std::optional<Value>{{type ? type : "",value}} : std::nullopt;
                if (auto it=self.routes.find(id); it!=self.routes.end()) {
                    auto& route = it->second;
                    if (value && route.target == value) {
                        if (route.legacyOverride) pw_metadata_set_property(self.metadata,id,"target.object",nullptr,nullptr);
                        else route.confirmed=true;
                    }
                    else if (route.confirmed) { route.abandoned=true; self.routeReady.store(false); self.restoreVolume(id,route); }
                }
            }
            // pavucontrol may move streams using legacy target.node instead.
            if (key && !std::strcmp(key,"target.node")) {
                if (auto it=self.routes.find(id); it!=self.routes.end() && !it->second.abandoned) {
                    it->second.abandoned=true; it->second.legacyOverride=true; self.routeReady.store(false);
                    self.restoreVolume(id,it->second);
                    // target.object takes precedence over target.node. Remove only
                    // our override; restoring the old value would mask the user's move.
                    const auto current=self.targets.find(id);
                    if (current!=self.targets.end() && current->second && current->second->text==it->second.target)
                        pw_metadata_set_property(self.metadata,id,"target.object",nullptr,nullptr);
                }
            }
        } catch (...) { self.failed=true; self.routeReady.store(false); }
        pw_thread_loop_signal(self.loop,false);
        return 0;
    }
    static void streamState(void *data, pw_stream_state, pw_stream_state state, const char *) {
        if (state == PW_STREAM_STATE_ERROR) static_cast<Impl*>(data)->streamError.store(true);
    }
    static void captureProcess(void *data) noexcept {
        auto& self = *static_cast<Impl*>(data);
        auto *buffer = pw_stream_dequeue_buffer(self.capture);
        if (!buffer) return;
        auto *b=buffer->buffer;
        if (b->n_datas && b->datas[0].data && b->datas[0].chunk) {
            auto& d=b->datas[0];
            const auto offset=std::min(d.chunk->offset,d.maxsize);
            const auto bytes=std::min(d.chunk->size,d.maxsize-offset);
            if (d.chunk->stride == 4 || d.chunk->stride == 0) {
                const auto *samples=static_cast<const char*>(d.data)+offset;
                self.render(samples,bytes/4);
                self.captured.fetch_add(bytes/4,std::memory_order_relaxed);
            }
        }
        pw_stream_queue_buffer(self.capture,buffer);
    }
    void render(const char *source, uint32_t frames) noexcept {
        MixState next;
        while (states.pop(next)) current=next;
        const auto now=monotonicNs();
        const bool mute=current.hardMute || hardMute.load(std::memory_order_relaxed) ||
            (emergencyMute && emergencyMute->load(std::memory_order_relaxed)) ||
            (hostPaused && hostPaused->load(std::memory_order_relaxed)) ||
            !routeReady.load(std::memory_order_relaxed) || now<current.time || now-current.time>current.lifetime;
        if (mute) {
            output.flush(output.context);
            dsp=spotify_radio::SpatialProcessor(config.spatial,rate);
            return;
        }
        // Capture and the host stream both use 48 kHz. PipeWire performs device
        // conversion; no second desktop playback stream or clock is needed.
        for (uint32_t offset=0; offset<frames;) {
            const auto count=std::min<uint32_t>(8192,frames-offset);
            std::memcpy(input.data(),source+offset*4,count*4);
            dsp.setRadioVolume(current.volume);
            if (!dsp.render(input.data(),processed.data(),count,current.gain,current.mode))
                std::fill_n(processed.data(),count*2,short{});
            for (uint32_t i=0;i<count*2;++i) samples[i]=processed[i]/32768.f;
            const auto written=std::min<size_t>(count*2,output.write(output.context,samples.data(),count*2));
            rendered.fetch_add(written/2,std::memory_order_relaxed);
            overruns.fetch_add(count-written/2,std::memory_order_relaxed);
            offset+=count;
        }
    }
    void makeStream() {
        auto *props=pw_properties_new(PW_KEY_APP_NAME,"Spotify Radio", PW_KEY_MEDIA_TYPE,"Audio",
            PW_KEY_MEDIA_CATEGORY,"Capture", PW_KEY_MEDIA_ROLE,"Music",
            PW_KEY_NODE_NAME,sinkName.c_str(), PW_KEY_NODE_DESCRIPTION,"Spotify Radio (private capture)",
            PW_KEY_MEDIA_CLASS,"Audio/Sink", PW_KEY_NODE_AUTOCONNECT,"false",
            PW_KEY_NODE_VIRTUAL,"true", PW_KEY_NODE_LATENCY,"512/48000",
            "priority.session","0", "node.want-driver","true", "object.linger","false", nullptr);
        if (!props) throw std::runtime_error("PipeWire properties allocation failed");
        capture=pw_stream_new(core,"Spotify Radio Capture",props);
        if (!capture) throw std::runtime_error("PipeWire stream allocation failed");
        static const auto events=[] { pw_stream_events e{}; e.version=PW_VERSION_STREAM_EVENTS; e.state_changed=streamState; e.process=captureProcess; return e; }();
        pw_stream_add_listener(capture,&captureListener,&events,this);
        uint8_t storage[1024]; spa_pod_builder builder=SPA_POD_BUILDER_INIT(storage,sizeof storage);
        spa_audio_info_raw format{}; format.format=SPA_AUDIO_FORMAT_S16; format.rate=rate; format.channels=2;
        format.position[0]=SPA_AUDIO_CHANNEL_FL; format.position[1]=SPA_AUDIO_CHANNEL_FR;
        const spa_pod *params[]={spa_format_audio_raw_build(&builder,SPA_PARAM_EnumFormat,&format)};
        // The host's PCM writer may take its queue lock: run on the PipeWire
        // main loop instead of its real-time data thread.
        if (pw_stream_connect(capture,PW_DIRECTION_INPUT,PW_ID_ANY,PW_STREAM_FLAG_MAP_BUFFERS,params,1)<0)
            throw std::runtime_error("PipeWire capture connection failed");
    }
    void start() {
        if (!config.dataDir.empty()) {
            journalLock.fd=open((config.dataDir/"routes.lock").c_str(),O_CREAT|O_RDWR|O_CLOEXEC|O_NOFOLLOW,0600);
            if (journalLock.fd<0 || flock(journalLock.fd,LOCK_EX|LOCK_NB)<0)
                throw std::runtime_error("Another radio instance owns the route recovery journal");
        }
        loop=pw_thread_loop_new("spotify-radio",nullptr);
        if (!loop) throw std::runtime_error("Cannot create PipeWire loop");
        context=pw_context_new(pw_thread_loop_get_loop(loop),nullptr,0);
        if (!context) throw std::runtime_error("Cannot create PipeWire context");
        core=pw_context_connect(context,nullptr,0);
        if (!core) throw std::runtime_error("Cannot connect to PipeWire");
        static const auto coreEvents=[] { pw_core_events e{}; e.version=PW_VERSION_CORE_EVENTS; e.info=coreInfo; e.done=coreDone; e.error=coreError; return e; }();
        pw_core_add_listener(core,&coreListener,&coreEvents,this);
        registry=pw_core_get_registry(core,PW_VERSION_REGISTRY,0);
        if (!registry) throw std::runtime_error("Cannot get PipeWire registry");
        static const pw_registry_events registryEvents{PW_VERSION_REGISTRY_EVENTS,global,removed};
        pw_registry_add_listener(registry,&registryListener,&registryEvents,this);
        makeStream();
        if (pw_thread_loop_start(loop)<0) throw std::runtime_error("Cannot start PipeWire loop");
        started=true;
        LoopLock lock(loop); roundtrip(); roundtrip(); // Registry, then bound object properties.
        if (failed || !synchronized) throw std::runtime_error("PipeWire startup timed out or failed");
    }
    std::string captureTarget(uint32_t id) const {
        if (legacyTargets.contains(id)) return {}; // A manual legacy move wins.
        const auto value=targets.find(id);
        if (value!=targets.end() && value->second) return value->second->text;
        const auto node=nodes.find(id);
        if (node==nodes.end()) return {};
        const auto prop=node->second->props.find(PW_KEY_TARGET_OBJECT);
        return prop==node->second->props.end() ? "" : prop->second;
    }
    uint32_t nodeSerial(const std::string& serial) const {
        for (const auto& [id,node]:nodes) {
            const auto p=node->props.find(PW_KEY_OBJECT_SERIAL);
            if (p!=node->props.end() && p->second==serial) return id;
        }
        return PW_ID_ANY;
    }
    uint32_t portSerial(const std::string& serial,uint32_t node) const {
        for (const auto& [id,port]:ports) if (port.serial==serial && port.node==node) return id;
        return PW_ID_ANY;
    }
    bool directCapture(uint32_t source,uint32_t destination) {
        const auto from=nodes.find(source), to=nodes.find(destination);
        if (from==nodes.end() || to==nodes.end() || to->second->props[PW_KEY_MEDIA_CLASS]!="Stream/Input/Audio") return false;
        const auto target=captureTarget(destination);
        if (target.empty() || (target!=from->second->props[PW_KEY_OBJECT_SERIAL] && target!=from->second->props[PW_KEY_NODE_NAME])) return false;
        // Never disconnect a mixed recording or a microphone capture.
        return std::none_of(links.begin(),links.end(),[&](const auto& entry) {
            return entry.second.input==destination && entry.second.output!=source;
        });
    }
    void isolateCaptures(uint32_t source,const Route& route) {
        const auto owned=targets.find(source);
        if (!route.confirmed || route.abandoned || owned==targets.end() || !owned->second || owned->second->text!=route.target) return;
        for (const auto& [id,link]:links) {
            if (link.output!=source || pendingRemovals.contains(id) || !directCapture(source,link.input)) continue;
            const auto from=ports.find(link.outputPort), to=ports.find(link.inputPort);
            if (from==ports.end() || to==ports.end() || from->second.node!=source || to->second.node!=link.input) continue;
            const auto exists=std::any_of(captures.begin(),captures.end(),[&](const auto& c) {
                return c.outputPort==from->second.serial && c.inputPort==to->second.serial;
            });
            if (!exists) {
                if (captures.size()+routes.size()>=256) throw std::runtime_error("Too many Spotify capture links to journal safely");
                captures.push_back({route.serial,nodes.at(link.input)->props[PW_KEY_OBJECT_SERIAL],from->second.serial,to->second.serial,
                    captureTarget(link.input),link.passive,link.async});
                journal(); // Durable ownership precedes destruction of any external link.
            }
            if (pw_registry_destroy(registry,id)<0) throw std::runtime_error("PipeWire denied direct Spotify capture isolation");
            pendingRemovals.insert(id);
        }
    }
    void restoreCaptures(bool abandonedOnly) {
        std::vector<bool> done(captures.size());
        std::vector<pw_proxy*> created;
        for (size_t i=0;i<captures.size();++i) {
            const auto& c=captures[i];
            const auto source=nodeSerial(c.source), destination=nodeSerial(c.destination);
            const auto out=portSerial(c.outputPort,source), in=portSerial(c.inputPort,destination);
            if (source==PW_ID_ANY || destination==PW_ID_ANY || out==PW_ID_ANY || in==PW_ID_ANY ||
                captureTarget(destination)!=c.target || !directCapture(source,destination)) { done[i]=true; continue; }
            const auto route=routes.find(source);
            if (abandonedOnly && route!=routes.end() && !route->second.abandoned) continue;
            if (route!=routes.end() && route->second.volume && *route->second.volume!=unity && nodes.at(source)->limits==unity) continue;
            if (std::any_of(links.begin(),links.end(),[&](const auto& entry) {
                return entry.second.outputPort==out && entry.second.inputPort==in;
            })) { done[i]=true; continue; }
            const auto fromNode=std::to_string(source), toNode=std::to_string(destination), fromPort=std::to_string(out), toPort=std::to_string(in);
            auto* props=pw_properties_new(PW_KEY_LINK_OUTPUT_NODE,fromNode.c_str(),PW_KEY_LINK_INPUT_NODE,toNode.c_str(),
                PW_KEY_LINK_OUTPUT_PORT,fromPort.c_str(),PW_KEY_LINK_INPUT_PORT,toPort.c_str(),PW_KEY_OBJECT_LINGER,"true",nullptr);
            if (!props) continue;
            if (!c.passive.empty()) pw_properties_set(props,PW_KEY_LINK_PASSIVE,c.passive.c_str());
            if (!c.async.empty()) pw_properties_set(props,"link.async",c.async.c_str());
            auto* proxy=static_cast<pw_proxy*>(pw_core_create_object(core,"link-factory",PW_TYPE_INTERFACE_Link,PW_VERSION_LINK,&props->dict,0));
            pw_properties_free(props);
            if (proxy) {created.push_back(proxy); done[i]=true;}
        }
        if (!created.empty()) roundtrip();
        for (auto* proxy:created) pw_proxy_destroy(proxy);
        if (failed || (!created.empty() && !synchronized))
            throw std::runtime_error("PipeWire could not restore direct Spotify capture links");
        // Clear restored records so a subsequent manual unlink cannot be undone
        // by the next process. Missing/recycled endpoints are never resurrected.
        bool changed=false;
        for (size_t i=captures.size();i>0;--i) if (done[i-1]) {captures.erase(captures.begin()+i-1);changed=true;}
        if (changed) journal();
    }
    void journal() {
        if (config.dataDir.empty()) return;
        const auto tmp=config.dataDir/"routes.tmp";
        { std::ofstream out(tmp);
          out << cookie << '\n';
          for (const auto& [id,r]:routes) {
              (void)id; if (r.abandoned && !r.volume) continue;
              out << std::quoted(r.serial) << ' ' << std::quoted(r.target) << ' ' << bool(r.original) << ' '
                  << std::quoted(r.original ? r.original->type : "") << ' '
                  << std::quoted(r.original ? r.original->text : "") << ' ' << bool(r.volume) << ' '
                  << (r.volume ? r.volume->min : 0) << ' ' << (r.volume ? r.volume->max : 0) << '\n';
          }
          for (const auto& c:captures)
              out << "@capture " << std::quoted(c.source) << ' ' << std::quoted(c.destination) << ' '
                  << std::quoted(c.outputPort) << ' ' << std::quoted(c.inputPort) << ' ' << std::quoted(c.target) << ' '
                  << std::quoted(c.passive) << ' ' << std::quoted(c.async) << '\n';
          out.flush(); if (!out) throw std::runtime_error("Cannot write audio route recovery journal"); }
        const int fd=open(tmp.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
        if (fd<0) throw std::runtime_error("Cannot sync audio route recovery journal");
        const int result=fsync(fd); close(fd);
        if (result<0) throw std::runtime_error("Cannot sync audio route recovery journal");
        std::filesystem::rename(tmp,config.dataDir/"routes");
    }
    void recover() {
        if (recovered || !metadata) return;
        if (!config.dataDir.empty()) {
            std::ifstream in(config.dataDir/"routes"); uint32_t oldCookie{};
            if (in >> oldCookie && oldCookie==cookie) {
                std::string serial,target,type,original; bool has{};
                unsigned count=0;
                std::map<uint32_t,std::string> restoring;
                std::map<uint32_t,VolumeLimits> restoringVolumes;
                std::vector<CaptureLink> recoveryCaptures;
                std::string line; std::getline(in,line);
                while (++count<=256 && std::getline(in,line)) {
                    std::istringstream record(line);
                    if (line.starts_with("@capture ")) {
                        std::string tag;CaptureLink c;
                        if (record >> tag >> std::quoted(c.source) >> std::quoted(c.destination) >> std::quoted(c.outputPort) >>
                            std::quoted(c.inputPort) >> std::quoted(c.target) >> std::quoted(c.passive) >> std::quoted(c.async))
                            recoveryCaptures.push_back(std::move(c));
                        continue;
                    }
                    if (!(record >> std::quoted(serial) >> std::quoted(target) >> has >> std::quoted(type) >> std::quoted(original))) continue;
                    bool hasVolume=false; VolumeLimits volume;
                    const bool restoreLimits=(record >> hasVolume >> volume.min >> volume.max) && hasVolume && volume.valid();
                    for (const auto& [id,node]:nodes) {
                        if (node->props[PW_KEY_OBJECT_SERIAL]!=serial) continue;
                        if (restoreLimits && !node->limits) return; // Await initial bound parameters.
                        if (restoreLimits && node->limits==unity) {
                            if (!setLimits(*node,volume)) throw std::runtime_error("Spotify volume recovery denied");
                            restoringVolumes.emplace(id,volume);
                        }
                        const auto current=targets.find(id);
                        // A user's later route always wins. A different server cookie or
                        // object serial cannot inherit a previous stream's restoration.
                        if (current!=targets.end() && current->second && current->second->text==target) {
                            if (pw_metadata_set_property(metadata,id,"target.object",has ? type.c_str() : nullptr,has ? original.c_str() : nullptr)<0)
                                throw std::runtime_error("Audio route recovery denied");
                            if (!has || original!=target) restoring.emplace(id,target);
                        }
                    }
                }
                // Metadata is implemented by WirePlumber, a different client.
                // A core sync does not acknowledge its property notification.
                // Wait before taking a new snapshot, or the dead sink becomes
                // the next instance's alleged original route.
                timespec deadline{}; pw_thread_loop_get_time(loop,&deadline,1000000000);
                const auto pending=[&] {
                    return std::any_of(restoringVolumes.begin(),restoringVolumes.end(),[&](const auto& entry) {
                        const auto node=nodes.find(entry.first);
                        return node!=nodes.end() && node->second->limits!=entry.second;
                    }) || std::any_of(restoring.begin(),restoring.end(),[&](const auto& entry) {
                        const auto it=targets.find(entry.first);
                        return it!=targets.end() && it->second && it->second->text==entry.second;
                    });
                };
                while (!failed && pending())
                    if (pw_thread_loop_timed_wait_full(loop,&deadline)<0) break;
                if (failed || pending()) throw std::runtime_error("Audio route recovery timed out");
                captures=std::move(recoveryCaptures);
                restoreCaptures(false);
            }
        }
        recovered=true;
        journal();
    }
    void waitRestored() {
        if (failed || !capture) return;
        const auto sink=pw_stream_get_node_id(capture);
        timespec deadline{}; pw_thread_loop_get_time(loop,&deadline,1000000000);
        // A core sync only acknowledges metadata writes. The policy manager must
        // finish relinking before removal, or it can send an unsolicited MPRIS Pause.
        auto attached=[&] {
            return std::any_of(links.begin(),links.end(),[&](const auto& link){return link.second.input==sink;});
        };
        while (!failed && attached())
            if (pw_thread_loop_timed_wait_full(loop,&deadline)<0) break;
    }
    void restore() {
        routeReady.store(false);
        if (!metadata || failed) return;
        for (const auto& [id,route]:routes) restoreVolume(id,route);
        // Observe the restored source volume before reconnecting desktop audio.
        timespec deadline{}; pw_thread_loop_get_time(loop,&deadline,1000000000);
        const auto pending=[&] {
            return std::any_of(routes.begin(),routes.end(),[&](const auto& entry) {
                const auto node=nodes.find(entry.first); const auto& route=entry.second;
                return route.volume && *route.volume!=unity && node!=nodes.end() &&
                    node->second->props[PW_KEY_OBJECT_SERIAL]==route.serial && node->second->limits==unity;
            });
        };
        while (!failed && pending()) if (pw_thread_loop_timed_wait_full(loop,&deadline)<0) break;
        for (auto& [id,route]:routes) {
            const auto node=nodes.find(id);
            if (route.abandoned || node==nodes.end() || node->second->props[PW_KEY_OBJECT_SERIAL]!=route.serial) continue;
            const auto target=targets.find(id);
            if (target==targets.end() || !target->second || target->second->text!=route.target) continue;
            pw_metadata_set_property(metadata,id,"target.object",route.original ? route.original->type.c_str() : nullptr,
                route.original ? route.original->text.c_str() : nullptr);
        }
        restoreCaptures(false);
    }
    AudioStats service(uint32_t pid) {
        LoopLock lock(loop);
        if (failed || streamError.load()) throw std::runtime_error(failure.empty() ? "PipeWire stream disconnected" : failure);
        AudioStats stats{captured.load(),rendered.load(),underruns.load(),overruns.load(),0,"Waiting for Spotify local audio"};
        if (!metadata) { stats.status="Waiting for WirePlumber default metadata"; return stats; }
        recover();
        if (!recovered) { stats.status="Waiting for Spotify volume recovery"; return stats; }
        const auto sinkId=pw_stream_get_node_id(capture);
        const auto sink=nodes.find(sinkId);
        if (sink==nodes.end() || sink->second->props[PW_KEY_OBJECT_SERIAL].empty()) return stats;
        const auto sinkSerial=sink->second->props[PW_KEY_OBJECT_SERIAL];
        restoreCaptures(true);
        if (player.first!=pid) player={pid,sandbox(pid)};
        const bool reconcile=std::exchange(graphChanged,false);
        bool verified=true, manual=false;
        for (auto& [id,node]:nodes) {
            auto& p=node->props;
            if (p[PW_KEY_MEDIA_CLASS]!="Stream/Output/Audio") continue;
            bool selected=false;
            {
                std::string name=p[PW_KEY_APP_NAME], binary=p[PW_KEY_APP_PROCESS_BINARY];
                std::transform(name.begin(),name.end(),name.begin(),[](unsigned char c){return char(std::tolower(c));});
                uint32_t process{};
                const auto client=clients.find(integer(p[PW_KEY_CLIENT_ID]));
                if (const auto at=p.find(PW_KEY_APP_PROCESS_ID); at!=p.end()) {
                    // Keep per-stream identity for bridges such as PulseAudio.
                    process=integer(at->second);
                } else if (client!=clients.end()) {
                    process=client->second->pid;
                }
                const bool boxed=client!=clients.end() && client->second->sandbox==player.second;
                selected=(name=="spotify" || binary=="spotify") && (boxed || descendant(process,pid));
            }
            if (!selected) continue;
            auto it=routes.find(id);
            if (it==routes.end()) {
                if (p["node.dont-move"]=="true" || p["node.dont-fallback"]=="true") {
                    stats.status="Spotify stream forbids safe routing"; verified=false; continue;
                }
                Route route; route.serial=p[PW_KEY_OBJECT_SERIAL]; route.target=sinkSerial; route.original=targets[id];
                it=routes.emplace(id,std::move(route)).first;
                journal(); // Persist ownership before changing any desktop route.
                if (pw_metadata_set_property(metadata,id,"target.object","Spa:Id",sinkSerial.c_str())<0)
                    throw std::runtime_error("PipeWire denied Spotify routing");
            }
            if (it->second.abandoned) { manual=true; continue; }
            if (reconcile) isolateCaptures(id,it->second);
            bool linked=false, other=false;
            for (const auto& [linkId,pair]:links) {
                (void)linkId;
                if (pair.output==id) { linked |= pair.input==sinkId; other |= pair.input!=sinkId; }
            }
            auto& route=it->second;
            const bool exclusive=route.confirmed && linked && !other;
            if (exclusive && node->limits) {
                if (!route.volume) {
                    route.volume=node->limits;
                    journal(); // Persist source-volume ownership before bypassing its slider.
                    if (!setLimits(*node,unity)) throw std::runtime_error("PipeWire denied Spotify volume bypass");
                } else if (route.volumeConfirmed && node->limits!=unity) {
                    route.abandoned=true; manual=true;
                }
                if (node->limits==unity) route.volumeConfirmed=true;
            }
            // Clamp only effective gain. Spotify retains its own slider value,
            // including zero, and desktop playback regains it on restoration.
            verified &= exclusive && route.volumeConfirmed && node->limits==unity;
            ++stats.routed;
        }
        routeReady.store(verified && stats.routed>0 && !manual);
        if (manual) stats.status="Manual audio route detected; radio capture suspended until restart";
        else if (stats.routed) stats.status=verified ? "Spotify audio routed" :
            (!pendingRemovals.empty() ? "Waiting for direct Spotify capture isolation" : "Waiting for exclusive Spotify routing");
        return stats;
    }
};
PipeWireAudio::PipeWireAudio(const AudioConfig& config, sr_output output, const std::atomic<bool> *mute, const std::atomic<bool> *paused) : impl_(std::make_unique<Impl>(config,output,mute,paused)) { impl_->start(); }
PipeWireAudio::~PipeWireAudio()=default;
void PipeWireAudio::update(MixState state) {
    // At most one publication per 20 ms worker cycle. If output is suspended,
    // retain silence rather than blocking the desktop worker.
    impl_->states.push(state);
    impl_->hardMute.store(state.hardMute,std::memory_order_relaxed);
}
AudioStats PipeWireAudio::service(uint32_t pid) { return impl_->service(pid); }
}
