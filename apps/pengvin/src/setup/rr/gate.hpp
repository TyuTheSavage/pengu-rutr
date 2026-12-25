#pragma once
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace rr {
// What a group of a pass covers of the picture, and where the mask for it is.
struct Cells {
    uint32_t width, height, reach, span, turned, first, stride, rows;
};
// The groups of a pass that run, as `list.comp` writes them: those of a band behind those of the one before it.
struct Listing {
    Cells cells;
    uint32_t columns, count, behind, band, bands, to, sizes;

    uint32_t begin(uint32_t turn) const {
        return to + (turn ? (std::max(turn * band, behind) - behind) / cells.height * columns : 0);
    }
};

// Makes a shader take its group from the list that starts at the word pushed, and run as dispatched if that is 0.
struct Gate {
    enum Op : uint32_t {
        EntryPoint = 15, ExecutionMode = 16, TypeVoid = 19, TypeBool = 20, TypeInt = 21, TypeVector = 23,
        TypeRuntimeArray = 29, TypeStruct = 30, TypePointer = 32, TypeFunction = 33, Constant = 43,
        ConstantComposite = 44, Function = 54, FunctionEnd = 56, FunctionCall = 57, Variable = 59, Load = 61, Store = 62,
        AccessChain = 65, Decorate = 71, MemberDecorate = 72, CompositeConstruct = 80, CompositeExtract = 81, IAdd = 128,
        IMul = 132, INotEqual = 171, ShiftRight = 194, BitwiseAnd = 199, SelectionMerge = 247, Label = 248, Branch = 249,
        BranchConditional = 250, Return = 253, ExecutionModeId = 331,
    };
    enum Storage : uint32_t { Input = 1, Private = 6, PushConstant = 9, StorageBuffer = 12 };
    enum BuiltIn : uint32_t { WorkgroupId = 26, LocalInvocationId = 27, GlobalInvocationId = 28 };

    std::vector<uint32_t> words, notes, globals, body;
    size_t types{}, functions{};

    static void put(std::vector<uint32_t> &to, Op op, std::initializer_list<uint32_t> operands) {
        to.push_back(uint32_t(operands.size() + 1) << 16 | op);
        to.insert(to.end(), operands);
    }
    template <class F> void each(const std::vector<uint32_t> &in, size_t from, F body) const {
        for (size_t at = from, size; at < in.size(); at += size) {
            size = in[at] >> 16;
            if (!size || at + size > in.size()) throw std::runtime_error("Malformed denoiser shader");
            body(at, in[at] & 0xffff);
        }
    }
    uint32_t fresh() { return words[3]++; }
    uint32_t type(Op op, std::initializer_list<uint32_t> operands) {
        uint32_t found{};
        const auto look = [&](const std::vector<uint32_t> &in, size_t from) {
            each(in, from, [&](size_t at, uint32_t code) {
                if (!found && code == op && in[at] >> 16 == operands.size() + 2 &&
                    std::equal(operands.begin(), operands.end(), in.begin() + at + 2))
                    found = in[at + 1];
            });
        };
        look(words, 5);
        look(globals, 0);
        if (found) return found;
        found = fresh();
        globals.push_back(uint32_t(operands.size() + 2) << 16 | op);
        globals.push_back(found);
        globals.insert(globals.end(), operands);
        return found;
    }
    uint32_t declare(Op op, uint32_t kind, std::initializer_list<uint32_t> operands) {
        const uint32_t id = fresh();
        globals.push_back(uint32_t(operands.size() + 3) << 16 | op);
        globals.insert(globals.end(), {kind, id});
        globals.insert(globals.end(), operands);
        return id;
    }
    uint32_t emit(Op op, uint32_t kind, std::initializer_list<uint32_t> operands) {
        const uint32_t id = fresh();
        body.push_back(uint32_t(operands.size() + 3) << 16 | op);
        body.insert(body.end(), {kind, id});
        body.insert(body.end(), operands);
        return id;
    }

    std::vector<uint32_t> open(const uint32_t *code, size_t count, uint32_t binding) {
        words.assign(code, code + count);
        size_t entry{};
        uint32_t group{}, global{}, local{}, size[3]{};
        each(words, 5, [&](size_t at, uint32_t op) {
            if (op == EntryPoint) entry = at;
            if (op == ExecutionMode && words[at + 2] == 17) std::copy_n(&words[at + 3], 3, size);
            if (op == Decorate && words[at] >> 16 == 4 && words[at + 2] == 11) {
                if (words[at + 3] == LocalInvocationId) local = words[at + 1];
                if (words[at + 3] == WorkgroupId || words[at + 3] == GlobalInvocationId) {
                    (words[at + 3] == WorkgroupId ? group : global) = words[at + 1];
                    std::fill_n(&words[at], 4, 1u << 16);
                }
            }
            if (!types && op >= TypeVoid && op <= Variable) types = at;
            if (!functions && op == Function) functions = at;
        });
        if (words[1] < 0x10400 || !entry || !types || !functions || (global && !size[0]))
            throw std::runtime_error("Unexpected denoiser shader");
        const uint32_t main = words[entry + 2], wrapper = fresh();
        const uint32_t none = type(TypeVoid, {}), boolean = type(TypeBool, {}), number = type(TypeInt, {32, 0});
        const uint32_t triple = type(TypeVector, {number, 3}), call = type(TypeFunction, {none});
        std::vector<uint32_t> added;
        const auto variable = [&](uint32_t content, Storage storage) {
            added.push_back(declare(Variable, type(TypePointer, {storage, content}), {storage}));
            return added.back();
        };
        const auto input = [&](BuiltIn what) {
            const uint32_t id = variable(triple, Input);
            put(notes, Decorate, {id, 11, what});
            return id;
        };
        const auto block = [&](uint32_t content, Storage storage) {
            put(notes, Decorate, {content, 2});
            return variable(content, storage);
        };
        const uint32_t place = input(WorkgroupId);
        if (global && !local) local = input(LocalInvocationId);
        const uint32_t list = fresh(), mask = fresh(), start = fresh();
        put(globals, TypeRuntimeArray, {list, number});
        put(notes, Decorate, {list, 6, 4});
        put(globals, TypeStruct, {mask, list});
        put(notes, MemberDecorate, {mask, 0, 35, 0});
        put(notes, MemberDecorate, {mask, 0, 24});
        put(globals, TypeStruct, {start, number});
        put(notes, MemberDecorate, {start, 0, 35, 0});
        const uint32_t bits = block(mask, StorageBuffer), constants = block(start, PushConstant);
        put(notes, Decorate, {bits, 34, 0});
        put(notes, Decorate, {bits, 33, binding});
        const uint32_t bitPointer = type(TypePointer, {StorageBuffer, number}), startPointer = type(TypePointer, {PushConstant, number});
        const uint32_t own = type(TypePointer, {Private, triple}), part = type(TypePointer, {Private, number});
        for (const uint32_t id : {group, global})
            if (id) put(globals, Variable, {own, id, Private});
        const auto constant = [&](uint32_t value) { return declare(Constant, number, {value}); };
        const uint32_t zero = constant(0), sixteen = constant(16), low = constant(0xffff);

        put(body, Function, {none, wrapper, 0, call});
        const uint32_t top = fresh(), inside = fresh(), end = fresh();
        put(body, Label, {top});
        const uint32_t given = emit(Load, triple, {place});
        const uint32_t from = emit(Load, number, {emit(AccessChain, startPointer, {constants, zero})});
        const uint32_t chosen = variable(triple, Private);
        put(body, Store, {chosen, given});
        const uint32_t listed = emit(INotEqual, boolean, {from, zero});
        put(body, SelectionMerge, {end, 0});
        put(body, BranchConditional, {listed, inside, end});
        put(body, Label, {inside});
        const uint32_t at = emit(IAdd, number, {from, emit(CompositeExtract, number, {given, 0})});
        const uint32_t word = emit(Load, number, {emit(AccessChain, bitPointer, {bits, zero, at})});
        put(body, Store, {chosen, emit(CompositeConstruct, triple, {emit(BitwiseAnd, number, {word, low}), emit(ShiftRight, number, {word, sixteen}), zero})});
        put(body, Branch, {end});
        put(body, Label, {end});
        const uint32_t now = emit(Load, triple, {chosen});
        if (group) put(body, Store, {group, now});
        if (global) {
            const uint32_t sizes = declare(ConstantComposite, triple, {constant(size[0]), constant(size[1]), constant(size[2])});
            put(body, Store, {global, emit(IAdd, triple, {emit(IMul, triple, {now, sizes}), emit(Load, triple, {local})})});
        }
        emit(FunctionCall, none, {main});
        put(body, Return, {});
        put(body, FunctionEnd, {});

        const auto replaced = [&](uint32_t id) { return id && (id == group || id == global); };
        each(words, 5, [&](size_t at, uint32_t op) {
            if ((op == ExecutionMode || op == ExecutionModeId) && words[at + 1] == main) words[at + 1] = wrapper;
            if (op == Variable && replaced(words[at + 2])) std::fill_n(&words[at], 4, 1u << 16);
            if (op == AccessChain && replaced(words[at + 3])) words[at + 1] = part;
        });
        words[entry + 2] = wrapper;
        words.insert(words.end(), body.begin(), body.end());
        words.insert(words.begin() + functions, globals.begin(), globals.end());
        words.insert(words.begin() + types, notes.begin(), notes.end());
        const uint32_t length = words[entry] >> 16;
        words[entry] += uint32_t(added.size()) << 16;
        words.insert(words.begin() + entry + length, added.begin(), added.end());
        return std::move(words);
    }
};
}
