const APART: u64 = 12;
const WALKS: [f64; 8] = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6];
const LEAST: usize = 3;

pub struct Block {
    pub at: u64,
    pub off: Vec<bool>,
    pub guide: f64,
    pub took: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Effect {
    pub value: f64,
    pub error: f64,
}

struct Solved {
    score: f64,
    values: Vec<f64>,
    errors: Vec<f64>,
    rest: Vec<f64>,
}

fn factored(mut matrix: Vec<Vec<f64>>) -> Option<Vec<Vec<f64>>> {
    let size = matrix.len();
    let most = (0..size).map(|i| matrix[i][i]).fold(0.0, f64::max);
    for column in 0..size {
        for row in column..size {
            let inner: f64 = (0..column).map(|k| matrix[row][k] * matrix[column][k]).sum();
            let left = matrix[row][column] - inner;
            matrix[row][column] = if row == column {
                if left <= most * 1e-10 {
                    return None;
                }
                left.sqrt()
            } else {
                left / matrix[column][column]
            };
        }
    }
    Some(matrix)
}

fn halved(factor: &[Vec<f64>], right: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::with_capacity(right.len());
    for (row, &value) in factor.iter().zip(right) {
        let known: f64 = row.iter().zip(&out).map(|(a, b)| a * b).sum();
        out.push((value - known) / row[out.len()]);
    }
    out
}

fn solved(rows: &[Vec<f64>], took: &[f64], gaps: &[f64], joined: &[bool], walk: f64) -> Option<Solved> {
    let (count, width) = (rows.len(), rows.first()?.len());
    let mut scale = Vec::with_capacity(count);
    let mut white: Vec<Vec<f64>> = Vec::with_capacity(count);
    let mut before = 0.0;
    for pair in 0..count {
        let next = if joined[pair] { -1.0 / before } else { 0.0 };
        let own = 2.0 + walk * gaps[pair] + 1e-9 - if joined[pair] { 1.0 / before } else { 0.0 };
        let row = rows[pair].iter().chain([&took[pair]]).enumerate();
        white.push(row.map(|(at, value)| value - if joined[pair] { next * white[pair - 1][at] } else { 0.0 }).collect());
        scale.push(own);
        before = own;
    }
    let product = |a: usize, b: usize| -> f64 { white.iter().zip(&scale).map(|(row, scale)| row[a] * row[b] / scale).sum() };
    let factor = factored((0..width).map(|a| (0..width).map(|b| product(a, b)).collect()).collect())?;
    let half = halved(&factor, &(0..width).map(|a| product(a, width)).collect::<Vec<_>>());
    let inverse: Vec<Vec<f64>> = (0..width).map(|at| halved(&factor, &(0..width).map(|row| f64::from(u8::from(row == at))).collect::<Vec<_>>())).collect();
    let values: Vec<f64> = inverse.iter().map(|column| column.iter().zip(&half).map(|(a, b)| a * b).sum()).collect();
    let free = count.checked_sub(width).filter(|&free| free > 0)? as f64;
    let variance = (product(width, width) - half.iter().map(|value| value * value).sum::<f64>()).max(1e-12) / free;
    let spread: f64 = scale.iter().map(|scale| scale.ln()).sum::<f64>() + 2.0 * (0..width).map(|at| factor[at][at].ln()).sum::<f64>();
    Some(Solved {
        score: -0.5 * (free * variance.ln() + spread),
        errors: inverse.iter().map(|column| (column.iter().map(|value| value * value).sum::<f64>() * variance).sqrt()).collect(),
        rest: rows.iter().zip(took).map(|(row, took)| took - row.iter().zip(&values).map(|(a, b)| a * b).sum::<f64>()).collect(),
        values,
    })
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

pub fn effects(mut blocks: Vec<Block>, pieces: usize) -> Vec<Option<Effect>> {
    let mut out = vec![None; pieces];
    blocks.retain(|block| block.took.is_finite() && block.guide.is_finite());
    for again in [false, true] {
        let dropped: Vec<usize> = (0..pieces)
            .filter(|&piece| {
                let off = blocks.iter().filter(|block| block.off[piece]).count();
                off >= LEAST && blocks.len() - off >= LEAST
            })
            .collect();
        let guided = blocks.windows(2).any(|pair| pair[0].guide != pair[1].guide);
        let pairs: Vec<usize> = (1..blocks.len()).filter(|&at| blocks[at].at - blocks[at - 1].at <= APART).collect();
        if dropped.is_empty() || pairs.len() < dropped.len() + 20 {
            return out;
        }
        let rows: Vec<Vec<f64>> = pairs
            .iter()
            .map(|&at| {
                let (one, two) = (&blocks[at - 1], &blocks[at]);
                let pieces = dropped.iter().map(|&piece| f64::from(u8::from(two.off[piece])) - f64::from(u8::from(one.off[piece])));
                pieces.chain(guided.then_some(two.guide - one.guide)).collect()
            })
            .collect();
        let took: Vec<f64> = pairs.iter().map(|&at| blocks[at].took - blocks[at - 1].took).collect();
        let gaps: Vec<f64> = pairs.iter().map(|&at| (blocks[at].at - blocks[at - 1].at) as f64).collect();
        let joined: Vec<bool> = (0..pairs.len()).map(|pair| pair > 0 && pairs[pair - 1] + 1 == pairs[pair]).collect();
        let best = WALKS.iter().filter_map(|&walk| solved(&rows, &took, &gaps, &joined, walk)).max_by(|a, b| a.score.total_cmp(&b.score));
        let Some(best) = best else {
            return vec![None; pieces];
        };
        out = vec![None; pieces];
        for (at, &piece) in dropped.iter().enumerate() {
            out[piece] = Some(Effect { value: best.values[at], error: best.errors[at] });
        }
        let middle = median(best.rest.iter().copied());
        let scale = 1.4826 * median(best.rest.iter().map(|rest| (rest - middle).abs()));
        let wild: Vec<u64> = pairs.iter().zip(&best.rest).filter(|(_, rest)| scale > 0.0 && rest.abs() > 5.0 * scale).map(|(&at, _)| blocks[at].at).collect();
        if again || wild.is_empty() {
            break;
        }
        blocks.retain(|block| !wild.contains(&block.at));
    }
    out
}
