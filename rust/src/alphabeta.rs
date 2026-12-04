//! 탐색 AI 의 Rust 쪽. `eval/alphabeta.py` 와 `scripts/shared/material.py` 를 그대로 옮긴 것이다.
//!
//! 깊이를 정해 둔 negamax 알파베타이고 잎은 말 가치의 합이다. 루트의 수마다 창을 좁히지 않고
//! 정확한 점수를 내므로, 최고 점수의 수들은 수 순서와 무관하다. 여기서는 그 수들의 번호(`evaluate`
//! 가 내는 합법수의 순서)만 돌려주고, 여럿 중 하나를 시드로 고르는 일은 Python 에 둔다.
//!
//! 말 가치는 말 종류의 번호마다 하나다. 가치가 모두 0.5 의 배수이면 더하는 순서와 무관하게 Python
//! 과 같은 점수가 나온다 (탐색 AI 의 가치표가 그렇다).

use crate::gumbel::Played;
use crate::rules::{
    Ending, Move, Rules, Side, Source, height, kind_of, opponent, owner_of, piece_at,
};

/// 승패의 점수. 평가 함수의 값은 이보다 깊이만큼 이상 작아야 한다.
const WIN: f64 = 1_000_000.0;

struct Search<'a> {
    rules: &'a Rules,
    values: &'a [f64],
    played: Played,
}

/// 끝난 국면의 점수(둘 차례인 쪽 시점). 무승부는 0 이고 승패는 빠를수록 크다.
fn terminal_score(ending: Ending, side: Side, distance: u32) -> f64 {
    match ending.winner {
        None => 0.0,
        Some(winner) => {
            let score = WIN - f64::from(distance);
            if winner == side { score } else { -score }
        }
    }
}

impl Search<'_> {
    /// 둘 차례인 쪽 말 가치의 합 - 상대 말 가치의 합. 탑 아래 말과 손패의 말도 그 편의 말이다.
    fn material(&self, board: &[crate::rules::Tower], side: Side) -> f64 {
        let squares = self.rules.squares;
        let mut score = 0.0;
        for &tower in &board[..squares] {
            for tier in 0..height(tower) {
                let piece = piece_at(tower, tier);
                let value = self.values[kind_of(piece)];
                score += if owner_of(piece) == side { value } else { -value };
            }
        }
        for (owner, sign) in [(side, 1.0), (opponent(side), -1.0)] {
            let hand = board.get(squares + owner as usize).copied().unwrap_or(0);
            for (index, &kind) in self.rules.hand_kinds.iter().enumerate() {
                let left = self.rules.hand_left(hand, index);
                score += sign * f64::from(left) * self.values[kind];
            }
        }
        score
    }

    /// 잡기를 먼저(잡히는 말의 가치가 큰 순), 그다음 나머지. 받은 순서를 지킨다. 속도만 바꾼다.
    fn order(&self, board: &[crate::rules::Tower], side: Side, moves: &mut Vec<Move>) {
        let mut captures: Vec<(f64, Move)> = Vec::new();
        let mut rest: Vec<Move> = Vec::new();
        for &played in moves.iter() {
            let taken = self.taken(board, side, played);
            if taken > 0.0 {
                captures.push((taken, played));
            } else {
                rest.push(played);
            }
        }
        // 안정 정렬이라 같은 가치는 받은 순서다.
        captures.sort_by(|a, b| b.0.total_cmp(&a.0));
        moves.clear();
        moves.extend(captures.into_iter().map(|(_, played)| played));
        moves.extend(rest);
    }

    /// 수가 잡는 말의 가치. 帥 를 잡으면 무한이다. 놓기와 쌓기는 잡기가 아니다.
    fn taken(&self, board: &[crate::rules::Tower], side: Side, played: Move) -> f64 {
        if played.stack || matches!(played.source, Source::Hand(_)) {
            return 0.0;
        }
        let tower = board[played.target as usize];
        let mut total = 0.0;
        for tier in 0..height(tower) {
            let piece = piece_at(tower, tier);
            if owner_of(piece) == side {
                continue;
            }
            if kind_of(piece) == self.rules.marshal {
                return f64::INFINITY;
            }
            total += self.values[kind_of(piece)];
        }
        total
    }

    /// `depth` 수까지 본 마지막 국면의 점수(둘 차례인 쪽 시점). 창 밖의 값은 한계만 맞다.
    fn negamax(&mut self, depth: usize, mut alpha: f64, beta: f64, distance: u32) -> f64 {
        let (node, board) = self.played.last();
        let board = board.to_vec();
        let mut moves = Vec::new();
        let ending =
            self.rules.evaluate(&board, node.side, node.ply, node.earlier_occurrences, &mut moves);
        if let Some(ending) = ending {
            return terminal_score(ending, node.side, distance);
        }
        if depth == 0 {
            return self.material(&board, node.side);
        }
        self.order(&board, node.side, &mut moves);
        let mut best = f64::NEG_INFINITY;
        for played in moves {
            let score = -self.after(&board, node.side, node.ply, played, |search| {
                search.negamax(depth - 1, -beta, -alpha, distance + 1)
            });
            best = best.max(score);
            alpha = alpha.max(best);
            if alpha >= beta {
                break;
            }
        }
        best
    }

    /// `played` 를 둔 국면에서 `inside` 를 돌리고 그 국면을 지나온 국면에서 뺀다.
    fn after<T>(
        &mut self,
        board: &[crate::rules::Tower],
        side: Side,
        ply: u32,
        played: Move,
        inside: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let mut child = board.to_vec();
        self.rules.apply(&mut child, side, played);
        self.played.push(&child, opponent(side), ply + 1);
        let found = inside(self);
        self.played.pop();
        found
    }
}

/// `played` 의 마지막 국면에서 `depth` 수까지 본 최고 점수의 수들의 번호. 합법수의 순서(`Rules::
/// evaluate` 가 채우는 순서)이고, 끝난 국면이면 비어 있다.
pub fn best_moves(rules: &Rules, played: Played, depth: usize, values: &[f64]) -> Vec<usize> {
    let mut search = Search { rules, values, played };
    let (node, board) = search.played.last();
    let board = board.to_vec();
    let mut moves = Vec::new();
    let ending = rules.evaluate(&board, node.side, node.ply, node.earlier_occurrences, &mut moves);
    if ending.is_some() {
        return Vec::new();
    }
    let scores: Vec<f64> = moves
        .iter()
        .map(|&played| {
            -search.after(&board, node.side, node.ply, played, |search| {
                search.negamax(depth - 1, f64::NEG_INFINITY, f64::INFINITY, 1)
            })
        })
        .collect();
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    scores.iter().enumerate().filter(|&(_, &score)| score == best).map(|(index, _)| index).collect()
}
