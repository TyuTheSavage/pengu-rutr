import collections
import re
import struct
import subprocess
import sys
from pathlib import Path


ARITHMETIC = {
    'BitwiseAnd': 'and.b32', 'BitwiseOr': 'or.b32', 'BitwiseXor': 'xor.b32',
    'ShiftLeftLogical': 'shl.b32', 'ShiftRightLogical': 'shr.u32',
    'ShiftRightArithmetic': 'shr.s32', 'IAdd': 'add.u32', 'IMul': 'mul.lo.u32',
    'ISub': 'sub.u32', 'FMul': 'mul.rn.ftz.f32', 'VectorTimesScalar': 'mul.rn.ftz.f32',
    'FAdd': 'add.rn.ftz.f32', 'FSub': 'sub.rn.ftz.f32', 'FNegate': 'neg.ftz.f32',
    'ConvertUToF': 'cvt.rn.f32.u32', 'ConvertSToF': 'cvt.rn.f32.s32',
    'ConvertFToU': 'cvt.rzi.u32.f32', 'ConvertFToS': 'cvt.rzi.s32.f32',
    'LogicalOr': 'or.pred', 'LogicalAnd': 'and.pred', 'LogicalNot': 'not.pred',
    'BitFieldUExtract': 'bfe.u32', 'BitFieldSExtract': 'bfe.s32',
    'IEqual': 'setp.eq.u32', 'INotEqual': 'setp.ne.u32',
    'UGreaterThan': 'setp.gt.u32', 'UGreaterThanEqual': 'setp.ge.u32',
    'ULessThan': 'setp.lt.u32', 'ULessThanEqual': 'setp.le.u32',
    'SGreaterThan': 'setp.gt.s32', 'SGreaterThanEqual': 'setp.ge.s32',
    'SLessThan': 'setp.lt.s32', 'SLessThanEqual': 'setp.le.s32',
    'FOrdEqual': 'setp.eq.ftz.f32', 'FOrdGreaterThan': 'setp.gt.ftz.f32',
    'FOrdGreaterThanEqual': 'setp.ge.ftz.f32', 'FOrdLessThan': 'setp.lt.ftz.f32',
    'FOrdLessThanEqual': 'setp.le.ftz.f32', 'FUnordGreaterThan': 'setp.gtu.ftz.f32',
    'FUnordLessThanEqual': 'setp.leu.ftz.f32', 'FUnordGreaterThanEqual': 'setp.geu.ftz.f32', 'FUnordNotEqual': 'setp.neu.ftz.f32',
    'Bitcast': 'mov.b32', 'Fma': 'fma.rn.ftz.f32', 'FAbs': 'abs.ftz.f32',
    'FMax': 'max.ftz.f32', 'FMin': 'min.ftz.f32', 'Floor': 'cvt.rmi.ftz.f32.f32',
    'Sqrt': 'sqrt.approx.ftz.f32', 'InverseSqrt': 'rsqrt.approx.ftz.f32',
    'Exp2': 'ex2.approx.ftz.f32', 'Log2': 'lg2.approx.ftz.f32',
    'UMin': 'min.u32', 'UMax': 'max.u32', 'UDiv': 'div.u32',
}
SLOTS = [0, 1, 3, 12, 30, 37]
HEADER = '''.version 8.8
.target sm_{sm}, texmode_independent
.address_size 64
.visible .entry gather(.param .align 8 .b8 root[80]) .reqntid 128,1,1 {
.reg .u32 gx, lane, lx, ly, limit, base, warp, cta;
.reg .u64 table, globals, scratch;
.reg .pred outside;
'''
PROLOGUE = '''mov.u32 lane, %tid.x;
shr.u32 warp, lane, 5;
mov.u32 cta, %ctaid.x;
mad.lo.u32 gx, cta, 4, warp;
ld.param.u32 limit, [root+72];
setp.ge.u32 outside, gx, limit;
@outside ret;
ld.param.u32 base, [root+76];
add.u32 gx, gx, base;
and.b32 lane, lane, 31;
and.b32 lx, lane, 7;
shr.u32 ly, lane, 3;
ld.param.u64 table, [root+8];
ld.param.u32 base, [root+16];
cvt.u64.u32 scratch, base;
add.u64 scratch, table, scratch;
ld.global.nc.u64 globals, [scratch];
bfe.u64 globals, globals, 0, {bits};
shl.b64 globals, globals, {shift};'''
CBUF_ADDRESS = {'89': ('45', '4'), '120': ('51', '6')}


def constants(module):
    words = struct.unpack(f'<{len(module) // 4}I', module)
    result = {}
    pos = 5
    while pos < len(words):
        size, op = divmod(words[pos], 65536)
        if not size:
            raise ValueError('invalid instruction')
        if op == 43:
            result[f'%{words[pos + 2]}'] = sum(words[pos + 3 + i] << (32 * i) for i in range(size - 3))
        pos += size
    return result


def lower(module, assembly, sm):
    bits = constants(module)
    declaration, init, code, program = [], [], [], []
    kind, widths, variables, regs, types = {}, {}, {}, {}, {}
    edges = collections.defaultdict(list)
    pointers, builtin, resources, combined, specs = {}, {}, {}, {}, {}
    storage, handles = {}, {}
    local_size = None
    functions = 0

    def reg(t='b32'):
        name = f'r{len(types)}'
        types[name] = t
        declaration.append(f'.reg .{t} {name};')
        return name

    def at(key, index=0):
        group = regs[key]
        return group[0 if len(group) == 1 else index]

    def vec(key):
        return '{' + ','.join(regs[key]) + '}'

    def output(op, *args):
        code.append(f'{op} ' + ','.join(args) + ';')

    def move(dst, src, when=''):
        output(when + 'mov.' + types[dst], dst, src)

    def edge(source, dest, when=''):
        assign = []
        for target, value in edges[source, dest]:
            for dst, src in zip(regs[target], regs[value], strict=True):
                temp = reg(types[dst])
                move(temp, src)
                assign.append((dst, temp))
        for dst, tmp in assign:
            move(dst, tmp, when)
        output(when + 'bra', 'L' + dest[1:])

    for line in assembly.splitlines():
        row = line.split()
        if not row or row[0].startswith(';'):
            continue
        key = None
        if row[0].startswith('%'):
            key, row = row[0], row[2:]
        op, a = row[0][2:], row[1:]
        if op == 'ExecutionMode' and a[1] == 'LocalSize':
            local_size = tuple(map(int, a[2:]))
        if op == 'Decorate':
            if a[1] == 'Binding':
                resources[a[0]] = int(a[2])
            if a[1] == 'BuiltIn':
                builtin[a[0]] = a[2]
            if a[1] == 'SpecId':
                specs[a[0]] = int(a[2])
        if op == 'TypeInt':
            kind[key] = {'32': 'b32', '64': 'b64'}[a[0]]
        if op == 'TypeBool':
            kind[key] = 'pred'
        if op == 'TypeVector':
            widths[key], kind[key] = int(a[1]), kind.get(a[0], 'b32')
        if op == 'Function':
            functions += 1
            continue
        if op == 'Label':
            block = key
        if op == 'Variable':
            storage[key] = a[1]
            if a[1] == 'Function':
                variables[key] = [reg() for _ in range(4)]
        if key and op != 'Label' and (functions or op.startswith('Constant') or op in ('Undef', 'SpecConstant')):
            t = a[0]
            dtype = kind.get(t, 'b32')
            regs[key] = [reg(dtype) for _ in range(widths.get(t, 1))]
            if op in ('ConstantFalse', 'ConstantTrue', 'Constant', 'Undef'):
                if dtype == 'pred':
                    init.append(f'setp.eq.u32 {at(key)},0,{int(op != "ConstantTrue")};')
                else:
                    n = bits[key] if op == 'Constant' else 0
                    for dst in regs[key]:
                        init.append(f'mov.{dtype} {dst},0x{n:x};')
            if op == 'SpecConstant':
                slot = specs[key]
                assert slot in (0, 1)
                init.append(f'ld.param.u32 {at(key)},[root+{64 + 4 * slot}];')
            if op == 'ConstantComposite':
                regs[key] = [at(v) for v in a[1:]]
            if op == 'Phi':
                for value, source in zip(a[1::2], a[2::2], strict=True):
                    edges[source, block].append((key, value))
        if functions:
            program.append((op, key, a[1:] if key and op != 'Label' else a))
    assert functions == 1 and local_size == (8, 4, 1)

    def handle(binding, index):
        slot = SLOTS.index(binding)
        offset, stride, word, addr = reg(), reg(), reg(), reg('b64')
        output('ld.param.u32', offset, f'[root+{16 + 4 * slot}]')
        output('ld.param.u32', stride, f'[root+{40 + 4 * slot}]')
        output('mad.lo.u32', offset, index, stride, offset)
        output('cvt.u64.u32', addr, offset)
        output('add.u64', addr, 'table', addr)
        output('ld.global.nc.u32', word, f'[{addr}]')
        if binding == 1:
            output('shr.u32', word, word, '20')
        else:
            output('and.b32', word, word, '0xfffff')
        output('cvt.u64.u32', addr, word)
        return addr

    for op, key, a in program:
        if op in ('FunctionEnd', 'Phi', 'Variable', 'SelectionMerge', 'LoopMerge'):
            continue
        if op == 'Label':
            block = key
            code.append(f'L{key[1:]}:')
        elif op == 'Switch':
            assert len(a) == 2
            edge(block, a[1])
        elif op == 'Branch':
            edge(block, a[0])
        elif op == 'BranchConditional':
            predicate = reg('pred')
            move(predicate, at(a[0]))
            edge(block, a[1], '@' + predicate + ' ')
            edge(block, a[2])
        elif op == 'Return':
            code.append('ret;')
        elif op == 'ConvertUToPtr':
            pointers[key] = ('physical', at(a[0]), 0)
        elif op == 'AccessChain':
            obj, ix = a[0], a[-1]
            if obj in pointers:
                assert all(bits[i] == 0 for i in a[1:])
                pointers[key] = pointers[obj]
            elif obj in builtin:
                pointers[key] = ('input', builtin[obj], bits[ix])
            elif obj in variables:
                pointers[key] = ('local', obj, ix)
            elif obj in resources:
                pointers[key] = ('resource', resources[obj], ix)
            else:
                assert storage[obj] == 'PushConstant' and bits[ix] in (4, 5)
                pointers[key] = ('push', bits[ix] - 4, 0)
        elif op in ('Load', 'Store'):
            obj = a[0]
            store = op == 'Store'
            if obj in variables:
                dsts, srcs = (variables[obj], regs[a[1]]) if store else (regs[key], variables[obj])
                for dst, src in zip(dsts, srcs, strict=True):
                    move(dst, src)
                continue
            if obj in builtin:
                assert builtin[obj] == 'SubgroupLocalInvocationId'
                move(at(key), 'lane')
                continue
            route, x, y = pointers[obj]
            assert not store or route == 'local'
            if route == 'local':
                value = at(a[1] if store else key)
                if y in bits:
                    slot = variables[x][bits[y]]
                    move(slot, value) if store else move(value, slot)
                else:
                    assert not store
                    move(value, variables[x][0])
                    for i in range(1, 4):
                        test = reg('pred')
                        output('setp.eq.u32', test, at(y), str(i))
                        output('selp.b32', value, variables[x][i], value, test)
            elif route == 'input':
                move(at(key), {'WorkgroupId': ('gx',), 'LocalInvocationId': ('lx', 'ly')}[x][y])
            elif route == 'push':
                output('ld.param.u32', at(key), f'[root+{4 * x}]')
            elif route == 'resource' and x == 0:
                assert bits[y] in (0, 1)
                output('ld.global.nc.u64', at(key), f'[globals+{8 * bits[y]}]')
            elif route == 'resource':
                handles[key] = (x, handle(x, at(y)))
            elif route == 'physical':
                assert a[1:3] == ['Aligned', '4']
                for j, dst in enumerate(regs[key]):
                    output('ld.global.nc.b32', dst, f'[{x}+{4*j}]')
        elif op == 'SampledImage':
            combined[key] = (handles[a[0]], handles[a[1]])
        elif op == 'ImageWrite':
            binding, h = handles[a[0]]
            assert binding in (30, 37)
            address = f'[{h},{vec(a[1])}]'
            if binding == 30:
                output('sust.p.2d.v4.b32.zero', address, vec(a[2]))
            else:
                output('sust.p.2d.b32.zero', address, at(a[2]))
        elif op in ('ImageRead', 'ImageFetch'):
            binding, h = handles[a[0]]
            if op == 'ImageFetch':
                assert bits[a[3]] == 0 and binding in (3, 12)
            else:
                assert binding in (30, 37)
            ty = 'u32' if binding in (12, 37) else 'f32'
            samp = reg('b64')
            move(samp, '0')
            output(f'tex.2d.v4.{ty}.s32', vec(key), f'[{h},{samp},{vec(a[1])}]')
        elif op == 'ImageSampleExplicitLod':
            (binding, h), (slot, samp) = combined[a[0]]
            assert binding == 3 and slot == 1 and a[2] == 'Lod'
            output('tex.level.2d.v4.f32.f32', vec(key), f'[{h},{samp},{vec(a[1])}]', at(a[3]))
        elif op == 'CompositeConstruct':
            for dst, src in zip(regs[key], [r for item in a for r in regs[item]], strict=True):
                move(dst, src)
        elif op == 'CompositeExtract':
            assert len(a) == 2
            move(at(key), regs[a[0]][int(a[1])])
        elif op == 'CompositeInsert':
            assert len(a) == 3
            for j, dst in enumerate(regs[key]):
                move(dst, at(a[0]) if j == int(a[2]) else at(a[1], j))
        elif op == 'VectorShuffle':
            joined = regs[a[0]] + regs[a[1]]
            for dst, index in zip(regs[key], a[2:], strict=True):
                move(dst, joined[int(index)] if int(index) < len(joined) else '0')
        else:
            if op == 'ExtInst':
                op, a = a[1], a[2:]
            if op == 'UnpackHalf2x16':
                h = [reg('b16'), reg('b16')]
                output('mov.b32', '{' + ','.join(h) + '}', at(a[0]))
                for dst, src in zip(regs[key], h, strict=True):
                    output('cvt.f32.f16', dst, src)
                continue
            for j, dst in enumerate(regs[key]):
                args = [at(item, j) for item in a]
                first = args[0]
                wide = types[first] == 'b64'
                if op == 'Select' and types[dst] == 'pred':
                    move(dst, args[1], f'@{first} ')
                    move(dst, args[2], f'@!{first} ')
                elif op == 'Select':
                    output('selp.' + types[dst], dst, args[1], args[2], first)
                elif op == 'UConvert':
                    output('cvt.u32.u64' if wide else 'cvt.u64.u32', dst, first)
                elif op == 'IsNan':
                    output('setp.nan.f32', dst, first, first)
                elif op == 'FDiv':
                    output('div.approx.ftz.f32', dst, *args)
                elif op in ('FClamp', 'NClamp', 'SClamp'):
                    fmt = 's32' if op == 'SClamp' else 'ftz.f32'
                    output('max.' + fmt, dst, first, args[1])
                    output('min.' + fmt, dst, dst, args[2])
                elif op == 'Fract':
                    output('cvt.rmi.ftz.f32.f32', dst, first)
                    output('sub.rn.ftz.f32', dst, first, dst)
                elif op == 'Ldexp':
                    exponent = reg()
                    output('add.u32', exponent, args[1], '127')
                    output('shl.b32', exponent, exponent, '23')
                    output('mul.rn.ftz.f32', dst, first, exponent)
                else:
                    ins = ARITHMETIC[op]
                    output(ins.replace('32', '64') if wide else ins, dst, *args)
    size, shift = CBUF_ADDRESS[sm]
    prologue = PROLOGUE.replace('{bits}', size).replace('{shift}', shift)
    return '\n'.join([HEADER.replace('{sm}', sm), *declaration, prologue, *init, *code, '}', ''])


def assemble(name, sm):
    ptx = name.with_suffix('.ptx')
    module = name.with_suffix('.spv')
    subprocess.run(['spirv-opt', '-O', '--scalar-replacement=400', '--ssa-rewrite', '--simplify-instructions',
                    '--eliminate-dead-code-aggressive', '--compact-ids', name, '-o', module], check=True)
    asm = subprocess.check_output(['spirv-dis', '--raw-id', '--no-header', module], text=True)
    ptx.write_text(lower(module.read_bytes(), asm, sm))
    cubin = name.with_suffix('.cubin')
    p = subprocess.run(['ptxas', f'-arch=sm_{sm}', '--fmad=false', '-v', ptx, '-o', cubin], stderr=subprocess.PIPE, text=True)
    if p.returncode or '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' not in p.stderr:
        raise ValueError(p.stderr[:1200])
    gprs, barriers = map(int, re.search(r'Used (\d+) registers, used (\d+) barriers', p.stderr).groups())
    data = cubin.read_bytes()
    first = struct.unpack_from('<Q', data, 40)[0]
    stride, count, index = struct.unpack_from('<HHH', data, 58)
    sections = [struct.unpack_from('<IIQQQQIIQQ', data, first + i * stride) for i in range(count)]
    strings = data[sections[index][4]:][:sections[index][5]]
    code = b''
    for s in sections:
        label = strings[s[0]:].split(b'\0', 1)[0].decode()
        if label == '.text.gather':
            code = data[s[4]:][:s[5]]
        if label.startswith(('.rel.text', '.rela.text', '.nv.constant2.', '.nv.constant3.')):
            raise ValueError(label)
        if label.startswith('.nv.shared.') and s[5] > 1024:
            raise ValueError(s[5])
    assert 0 < len(code) <= 4194304 and len(code) % 128 == 0 and not barriers and 4 <= gprs <= 255
    name.with_suffix(f'.sm{sm}').write_bytes(struct.pack('<I', gprs) + code)


if __name__ == '__main__':
    for sm in sys.argv[2:]:
        assemble(Path(sys.argv[1]), sm)
