use super::*;

const TO_HISTORY: u32 = 0.1174f32.to_bits();
const FROM_HISTORY: u32 = 8.517_88_f32.to_bits();
const BRIGHTEST: f32 = 2.2;

pub fn finite_history(words: &[u32]) -> Option<Vec<u32>> {
    let mut instructions = Vec::new();
    let mut cursor = 5;
    while cursor < words.len() {
        let end = cursor + (words[cursor] >> 16) as usize;
        if end == cursor {
            return None;
        }
        instructions.push(words.get(cursor..end)?);
        cursor = end;
    }
    let find = |op: u32, args: &[u32]| {
        instructions
            .iter()
            .find(|w| opcode(w) == op && w.get(2..) == Some(args))
            .map(|w| w[1])
    };
    let constant = |float: u32, bits: u32| {
        instructions
            .iter()
            .find(|w| opcode(w) == OP_CONSTANT && w[1] == float && w[3..] == [bits])
            .map(|w| w[2])
    };
    let float = find(OP_TYPE_FLOAT, &[32])?;
    let colour = find(OP_TYPE_VECTOR, &[float, 3])?;
    let glsl = find(OP_EXT_INST_IMPORT, &literal(c"GLSL.std.450"))?;
    let zero = constant(float, 0)?;
    let to = constant(float, TO_HISTORY)?;
    let from = constant(float, FROM_HISTORY);
    let black = instructions.iter().position(|w| {
        opcode(w) == OP_CONSTANT_COMPOSITE && w[1] == colour && w[3..] == [zero; 3]
    })?;

    let scaled = || {
        instructions
            .iter()
            .filter(|w| opcode(w) == OP_VECTOR_TIMES_SCALAR)
    };
    let encoded: Vec<u32> = scaled().filter(|w| w[4] == to).map(|w| w[2]).collect();
    let decoded: Vec<u32> = scaled()
        .filter(|w| Some(w[4]) == from)
        .map(|w| w[3])
        .collect();
    let open = |w: &[u32]| {
        opcode(w) == OP_EXT_INST
            && w[1] == colour
            && w[3..5] == [glsl, GLSL_N_MAX]
            && w[6] == instructions[black][2]
            && (encoded.contains(&w[5]) || decoded.contains(&w[2]))
    };
    if !instructions.iter().any(|w| open(w)) {
        return None;
    }

    let brightest = words[3];
    let ceiling = brightest + 1;
    let mut out = words[..5].to_vec();
    out[3] += 2;
    for (index, w) in instructions.iter().enumerate() {
        if open(w) {
            inst(
                &mut out,
                OP_EXT_INST,
                &[w[1], w[2], glsl, GLSL_N_CLAMP, w[5], w[6], ceiling],
            );
        } else {
            out.extend_from_slice(w);
        }
        if index == black {
            inst(
                &mut out,
                OP_CONSTANT,
                &[float, brightest, BRIGHTEST.to_bits()],
            );
            inst(
                &mut out,
                OP_CONSTANT_COMPOSITE,
                &[colour, ceiling, brightest, brightest, brightest],
            );
        }
    }
    Some(out)
}
