//! 군의의 규칙과 신경망 입력. `engine/rules.py` 와 `games/mini_gungi.py` 를 그대로 옮긴 것이다.
//!
//! 규칙을 바꿀 때는 Python 과 함께 고친다. 사거리 표와 변형 설정은 Python 이 넘긴다 (ADR-0012).
//!
//! **국면의 칸**: 판은 `squares` 칸의 탑이고, 손패가 있는 변형은 그 뒤에 편마다 칸이 하나 더 붙는다
//! (`cells`). 손패 칸에는 손패 종류마다 남은 개수를 한 종류에 8비트로 담는다. 그래서 판을 비교하고
//! 해시하는 곳은 손패까지 함께 보고, 손패가 다른 국면은 다른 국면이다 (ADR-0013).

/// 한 칸의 탑. 아래(1단)부터 한 단에 8비트이고 빈 단은 0 이다. 말 하나는 [`piece`] 로 만든다.
pub type Tower = u32;

/// 탑 하나에 담을 수 있는 단의 수.
pub const TOWER_CAPACITY: usize = 4;
const PIECE_BITS: u32 = 8;

/// 선수는 0, 후수는 1.
pub type Side = u8;
pub const FIRST: Side = 0;
pub const SECOND: Side = 1;

pub fn opponent(side: Side) -> Side {
    1 - side
}

pub fn kind_of(piece: u8) -> usize {
    (piece as usize - 1) / 2
}

pub fn owner_of(piece: u8) -> Side {
    (piece - 1) & 1
}

pub fn height(tower: Tower) -> usize {
    (u32::BITS - tower.leading_zeros()).div_ceil(PIECE_BITS) as usize
}

/// `tier` 단(0 부터)의 말.
pub fn piece_at(tower: Tower, tier: usize) -> u8 {
    (tower >> (PIECE_BITS * tier as u32)) as u8
}

fn top(tower: Tower) -> u8 {
    piece_at(tower, height(tower) - 1)
}

fn push(tower: Tower, piece: u8) -> Tower {
    tower | (piece as u32) << (PIECE_BITS * height(tower) as u32)
}

fn without_top(tower: Tower) -> Tower {
    let below = PIECE_BITS * (height(tower) as u32 - 1);
    tower & ((1u64 << below) - 1) as u32
}

/// 수가 어디에서 오는지: 판의 칸, 또는 손패의 한 종류(놓기, `hand_kinds` 의 번호).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Square(u16),
    Hand(u8),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    pub source: Source,
    pub target: u16,
    pub stack: bool,
}

/// 끝난 사유. 번호는 `native.self_play` 가 읽는 순서다.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EndReason {
    MarshalCapture = 0,
    NoLegalMoves = 1,
    Repetition = 2,
    MoveLimit = 3,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Ending {
    /// `None` 이면 무승부다.
    pub winner: Option<Side>,
    pub reason: EndReason,
}

impl Ending {
    /// `side` 시점의 결과. 승 +1, 무 0, 패 -1.
    pub fn value_for(&self, side: Side) -> f64 {
        match self.winner {
            None => 0.0,
            Some(winner) if winner == side => 1.0,
            Some(_) => -1.0,
        }
    }
}

/// 한 방향의 1단 사거리. `reach` 가 `None` 이면 제한이 없다 (`engine.movement.Ray`).
#[derive(Clone, Copy)]
pub struct Ray {
    pub column_step: i32,
    pub row_step: i32,
    pub reach: Option<u32>,
}

pub struct Variant {
    pub width: usize,
    pub height: usize,
    pub max_tier: usize,
    pub move_limit: u32,
    pub repetition_limit: u32,
    /// 말 종류마다의 길. 종류의 번호는 텐서 평면의 순서(`BASIC_KINDS`)다.
    pub movement: Vec<Vec<Ray>>,
    pub marshal: usize,
    /// 텐서 평면이 나누는 단의 수.
    pub plane_tiers: usize,
    /// 손패가 되는 말 종류(말 종류의 번호). 행동 인덱스의 순서다. 손패가 없으면 비어 있다.
    pub hand_kinds: Vec<usize>,
    /// 손패 종류마다 한 편이 처음에 가진 개수.
    pub hand_counts: Vec<u32>,
}

/// 손패 한 종류의 개수를 담는 비트 수. 손패 칸 하나(`Tower`)에 종류 넷까지 담는다.
const HAND_BITS: u32 = 8;

pub struct Rules {
    pub squares: usize,
    width: usize,
    /// 국면의 칸 수: 판의 칸에 손패 칸(편마다 하나)이 붙는다. 손패가 없으면 `squares` 다.
    pub cells: usize,
    pub hand_kinds: Vec<usize>,
    hand_counts: Vec<u32>,
    max_tier: usize,
    move_limit: u32,
    repetition_limit: u32,
    pub kinds: usize,
    pub marshal: usize,
    plane_tiers: usize,
    /// (말, 단, 칸) 마다, 빈 판에서 뻗는 방향마다의 길: `targets` 의 [시작, 끝) 들.
    paths: Vec<Vec<(u32, u32)>>,
    targets: Vec<u16>,
}

impl Rules {
    pub fn new(variant: &Variant) -> Result<Rules, String> {
        let squares = variant.width * variant.height;
        let kinds = variant.movement.len();
        if squares == 0 || squares > 1 << 12 {
            return Err(format!("판의 칸 수가 맞지 않는다: {squares}"));
        }
        if variant.max_tier == 0 || variant.max_tier > TOWER_CAPACITY {
            return Err(format!("최대 단은 1 부터 {TOWER_CAPACITY} 까지다: {}", variant.max_tier));
        }
        if variant.max_tier > variant.plane_tiers {
            return Err("텐서 평면이 최대 단보다 적다".into());
        }
        if variant.marshal >= kinds || kinds * 2 > u8::MAX as usize {
            return Err("말 종류가 맞지 않는다".into());
        }
        if variant.repetition_limit < 2 || variant.move_limit == 0 {
            return Err("반복 한도는 2 이상, 수 제한은 1 이상이다".into());
        }
        let hand = variant.hand_kinds.len();
        if hand > (Tower::BITS / HAND_BITS) as usize || variant.hand_counts.len() != hand {
            return Err(format!("손패 종류는 {} 개까지다: {hand}", Tower::BITS / HAND_BITS));
        }
        if variant.hand_kinds.iter().any(|&kind| kind >= kinds || kind == variant.marshal)
            || variant.hand_counts.iter().any(|&count| count == 0 || count > u8::MAX as u32)
        {
            return Err("손패의 말 종류나 개수가 맞지 않는다".into());
        }
        let mut rules = Rules {
            squares,
            width: variant.width,
            cells: if hand == 0 { squares } else { squares + 2 },
            hand_kinds: variant.hand_kinds.clone(),
            hand_counts: variant.hand_counts.clone(),
            max_tier: variant.max_tier,
            move_limit: variant.move_limit,
            repetition_limit: variant.repetition_limit,
            kinds,
            marshal: variant.marshal,
            plane_tiers: variant.plane_tiers,
            paths: Vec::new(),
            targets: Vec::new(),
        };
        for kind in 0..kinds {
            for owner in [FIRST, SECOND] {
                for tier in 1..=variant.max_tier {
                    for square in 0..squares {
                        let paths = rules.paths_of(variant, kind, owner, tier as u32, square);
                        rules.paths.push(paths);
                    }
                }
            }
        }
        Ok(rules)
    }

    /// `RuleEngine._paths_of`: 사거리 표의 방향마다 하나, 가까운 칸부터.
    fn paths_of(
        &mut self,
        variant: &Variant,
        kind: usize,
        owner: Side,
        tier: u32,
        square: usize,
    ) -> Vec<(u32, u32)> {
        // 표의 앞은 선수의 앞이다.
        let facing = if owner == FIRST { 1 } else { -1 };
        let (width, height) = (variant.width as i32, variant.height as i32);
        let span = width.max(height) as u32;
        let (row, column) = ((square / variant.width) as i32, (square % variant.width) as i32);
        let mut paths = Vec::new();
        for ray in &variant.movement[kind] {
            let start = self.targets.len() as u32;
            for distance in 1..=ray.reach.map_or(span, |reach| reach + tier - 1) as i32 {
                let to_column = column + facing * ray.column_step * distance;
                let to_row = row + facing * ray.row_step * distance;
                if !(0..width).contains(&to_column) || !(0..height).contains(&to_row) {
                    break;
                }
                self.targets.push((to_row * width + to_column) as u16);
            }
            let end = self.targets.len() as u32;
            if end > start {
                paths.push((start, end));
            }
        }
        paths
    }

    fn paths_from(&self, piece: u8, tier: usize, square: usize) -> &[(u32, u32)] {
        let key = (piece as usize - 1) * self.max_tier + (tier - 1);
        &self.paths[key * self.squares + square]
    }

    /// 끝났으면 그 결과, 아니면 `None` 이고 `moves` 에 둘 수 있는 수를 채운다.
    ///
    /// 승패를 무승부보다 먼저 본다 (`RuleEngine._evaluate`).
    pub fn evaluate(
        &self,
        board: &[Tower],
        side: Side,
        ply: u32,
        earlier_occurrences: u32,
        moves: &mut Vec<Move>,
    ) -> Option<Ending> {
        moves.clear();
        let mut alive = [false; 2];
        for &tower in &board[..self.squares] {
            let mut rest = tower;
            while rest != 0 {
                let piece = rest as u8;
                if kind_of(piece) == self.marshal {
                    alive[owner_of(piece) as usize] = true;
                }
                rest >>= PIECE_BITS;
            }
        }
        for side in [FIRST, SECOND] {
            if !alive[side as usize] {
                return Some(Ending {
                    winner: Some(opponent(side)),
                    reason: EndReason::MarshalCapture,
                });
            }
        }
        self.piece_moves(board, side, moves);
        if moves.is_empty() {
            return Some(Ending { winner: Some(opponent(side)), reason: EndReason::NoLegalMoves });
        }
        let reason = if earlier_occurrences + 1 >= self.repetition_limit {
            EndReason::Repetition
        } else if ply >= self.move_limit {
            EndReason::MoveLimit
        } else {
            return None;
        };
        moves.clear();
        Some(Ending { winner: None, reason })
    }

    /// `RuleEngine._moves`·`_piece_moves`: 출발 칸 순서로, 방향마다 가까운 칸부터, 잡기 다음 쌓기.
    fn piece_moves(&self, board: &[Tower], side: Side, moves: &mut Vec<Move>) {
        for (square, &tower) in board[..self.squares].iter().enumerate() {
            if tower == 0 {
                continue;
            }
            let mover = top(tower);
            if owner_of(mover) != side {
                continue;
            }
            let tier = height(tower);
            let source = Source::Square(square as u16);
            for &(start, end) in self.paths_from(mover, tier, square) {
                for &target in &self.targets[start as usize..end as usize] {
                    let occupant = board[target as usize];
                    let plain = Move { source, target, stack: false };
                    if occupant == 0 {
                        moves.push(plain);
                        continue;
                    }
                    let (takes, stacks) = self.choices(mover, tier, occupant);
                    if takes {
                        moves.push(plain);
                    }
                    if stacks {
                        moves.push(Move { stack: true, ..plain });
                    }
                    // 점유된 칸은 단수와 무관하게 막는다 (ADR-0002, `blocks_path`).
                    break;
                }
            }
        }
        self.drops(board, side, moves);
    }

    /// `RuleEngine._drops`: 손패 종류 순서이고 종류 안에서는 칸 번호 순서다. 맨 위가 내 말인 칸
    /// 중 가장 앞줄까지, 빈칸이나 맨 위가 내 말인 칸에 놓는다.
    fn drops(&self, board: &[Tower], side: Side, moves: &mut Vec<Move>) {
        let hand = board.get(self.squares + side as usize).copied().unwrap_or(0);
        if hand == 0 {
            return;
        }
        let facing = if side == FIRST { 1i32 } else { -1 };
        let ahead = |square: usize| facing * (square / self.width) as i32;
        let front = (0..self.squares)
            .filter(|&square| board[square] != 0 && owner_of(top(board[square])) == side)
            .map(ahead)
            .max();
        let Some(front) = front else { return };
        for index in 0..self.hand_kinds.len() {
            if self.hand_left(hand, index) == 0 {
                continue;
            }
            for (square, &tower) in board[..self.squares].iter().enumerate() {
                if ahead(square) <= front && self.can_drop_on(tower, side) {
                    moves.push(Move {
                        source: Source::Hand(index as u8),
                        target: square as u16,
                        stack: false,
                    });
                }
            }
        }
    }

    pub fn hand_left(&self, hand: Tower, index: usize) -> u32 {
        (hand >> (HAND_BITS * index as u32)) & 0xFF
    }

    /// `RuleEngine._can_drop_on`: 帥 위와 꽉 찬 탑에는 못 놓는다.
    fn can_drop_on(&self, tower: Tower, side: Side) -> bool {
        if tower == 0 {
            return true;
        }
        let top = top(tower);
        owner_of(top) == side && kind_of(top) != self.marshal && height(tower) < self.max_tier
    }

    /// `RuleEngine._choices`: 말이 있는 칸에서 고를 수 있는 수 (잡기, 쌓기).
    fn choices(&self, mover: u8, tier: usize, occupant: Tower) -> (bool, bool) {
        let occupant_height = height(occupant);
        if occupant_height > tier {
            return (false, false);
        }
        let top = top(occupant);
        let stacks = occupant_height < self.max_tier
            && kind_of(top) != self.marshal
            && kind_of(mover) != self.marshal;
        (owner_of(top) != owner_of(mover), stacks)
    }

    /// 이 변형에 있을 수 있는 탑인지: 아는 말만, 빈 단 없이, 최대 단까지.
    pub fn holds(&self, tower: Tower) -> bool {
        let height = height(tower);
        height <= self.max_tier
            && (0..height)
                .all(|tier| (1..=self.kinds * 2).contains(&(piece_at(tower, tier) as usize)))
    }

    /// 이 변형에 있을 수 있는 손패 칸인지: 종류마다 처음 개수 이하이고 모르는 종류가 없다.
    pub fn holds_hand(&self, hand: Tower) -> bool {
        let known = HAND_BITS * self.hand_kinds.len() as u32;
        (known >= Tower::BITS || hand >> known == 0)
            && (0..self.hand_kinds.len())
                .all(|index| self.hand_left(hand, index) <= self.hand_counts[index])
    }

    /// 판의 `Tower` 와 손패 칸을 나눠 이 변형의 국면인지 본다. 아니면 이유를 돌려준다.
    pub fn check_cells(&self, cells: &[Tower]) -> Result<(), String> {
        if cells.len() != self.cells {
            return Err("판의 칸 수가 맞지 않는다".into());
        }
        if cells[..self.squares].iter().any(|&tower| !self.holds(tower)) {
            return Err("탑에 모르는 말이 있거나 최대 단을 넘는다".into());
        }
        if cells[self.squares..].iter().any(|&hand| !self.holds_hand(hand)) {
            return Err("손패가 이 변형의 손패가 아니다".into());
        }
        Ok(())
    }

    /// `side` 가 둔 합법수의 판을 `board` 에 남긴다. 합법수인지 다시 보지 않는다.
    pub fn apply(&self, board: &mut [Tower], side: Side, played: Move) {
        let source = match played.source {
            Source::Square(source) => source,
            Source::Hand(index) => {
                // 손패에서 하나 줄이고 도착 칸의 맨 위에 쌓는다.
                let slot = self.squares + side as usize;
                board[slot] -= 1 << (HAND_BITS * index as u32);
                let kind = self.hand_kinds[index as usize];
                let piece = (kind * 2) as u8 + side + 1;
                board[played.target as usize] = push(board[played.target as usize], piece);
                return;
            }
        };
        let from = board[source as usize];
        let mover = top(from);
        let mut below = board[played.target as usize];
        if !played.stack {
            // 이동이나 잡기다. 도착 칸의 적 말은 전부 사라지고 내 말은 남는다.
            let mut kept: Tower = 0;
            for tier in 0..height(below) {
                let piece = piece_at(below, tier);
                if owner_of(piece) == owner_of(mover) {
                    kept = push(kept, piece);
                }
            }
            below = kept;
        }
        board[source as usize] = without_top(from);
        board[played.target as usize] = push(below, mover);
    }

    /// 옮기기(출발 칸 * 도착 칸 * 쌓기 여부) 뒤에 놓기(손패 종류 * 도착 칸)가 온다 (ADR-0013).
    pub fn action_space_size(&self) -> usize {
        (2 * self.squares + self.hand_kinds.len()) * self.squares
    }

    pub fn action_index(&self, played: Move) -> usize {
        match played.source {
            Source::Square(source) => {
                let pair = source as usize * self.squares + played.target as usize;
                played.stack as usize * self.squares * self.squares + pair
            }
            Source::Hand(index) => {
                (2 * self.squares + index as usize) * self.squares + played.target as usize
            }
        }
    }

    /// 정규형 프레임의 행동 인덱스. 후수 차례면 칸을 180° 돌린다(놓기는 도착 칸만).
    pub fn canonical_action_index(&self, side: Side, played: Move) -> usize {
        if side == FIRST {
            return self.action_index(played);
        }
        let last = self.squares as u16 - 1;
        let source = match played.source {
            Source::Square(source) => Source::Square(last - source),
            hand @ Source::Hand(_) => hand,
        };
        self.action_index(Move { source, target: last - played.target, stack: played.stack })
    }

    pub fn planes(&self) -> usize {
        2 * self.kinds * self.plane_tiers + 2 * self.hand_kinds.len() + 2
    }

    /// 신경망 입력의 실수 개수.
    pub fn input_size(&self) -> usize {
        self.planes() * self.squares
    }

    /// `Gungi.encode`: 둘 차례인 쪽이 본 말 평면, 반복 횟수, 수 진행도.
    pub fn encode(
        &self,
        board: &[Tower],
        side: Side,
        ply: u32,
        earlier_occurrences: u32,
        out: &mut [f32],
    ) {
        let squares = self.squares;
        out.fill(0.0);
        for (square, &tower) in board[..squares].iter().enumerate() {
            let seen_at = if side == SECOND { squares - 1 - square } else { square };
            for tier in 0..height(tower) {
                let piece = piece_at(tower, tier);
                let owner = (owner_of(piece) != side) as usize;
                let plane = (owner * self.kinds + kind_of(piece)) * self.plane_tiers + tier;
                out[plane * squares + seen_at] = 1.0;
            }
        }
        // 손패: (나, 상대)의 종류마다 남은 개수를 처음 개수로 나눈 값으로 채운다.
        let mut plane = self.kinds * 2 * self.plane_tiers;
        for owner in [side, opponent(side)] {
            let hand = board.get(squares + owner as usize).copied().unwrap_or(0);
            for index in 0..self.hand_kinds.len() {
                let share = self.hand_left(hand, index) as f64 / self.hand_counts[index] as f64;
                out[plane * squares..(plane + 1) * squares].fill(share as f32);
                plane += 1;
            }
        }
        let counted = (self.planes() - 2) * squares;
        let repeated = earlier_occurrences as f64 / (self.repetition_limit - 1) as f64;
        out[counted..counted + squares].fill(repeated as f32);
        out[counted + squares..].fill((ply as f64 / self.move_limit as f64) as f32);
    }

    /// 둘 차례인 쪽이 본 탑. 답 기억의 열쇠를 만든다.
    pub fn seen_towers(&self, board: &[Tower], side: Side, out: &mut Vec<Tower>) {
        if side == FIRST {
            out.extend_from_slice(board);
            return;
        }
        // 주인을 바꾸는 것은 말 번호에서 1 을 더하거나 빼는 것이다. 손패 칸도 (나, 상대)로 바꾼다.
        out.extend(board[..self.squares].iter().rev().map(|&tower| {
            let mut swapped = 0;
            for tier in 0..height(tower) {
                let piece = piece_at(tower, tier);
                let swapped_piece = ((piece - 1) ^ 1) + 1;
                swapped |= (swapped_piece as u32) << (PIECE_BITS * tier as u32);
            }
            swapped
        }));
        if self.cells > self.squares {
            out.extend([board[self.squares + 1], board[self.squares]]);
        }
    }
}

/// 판 + 차례의 해시. 같음은 늘 판으로 확인한다.
pub fn board_hash(board: &[Tower], side: Side) -> u64 {
    let mut hash = mix(0x9E37_79B9_7F4A_7C15, side as u64);
    for pair in board.chunks(2) {
        let low = pair[0] as u64;
        let high = pair.get(1).copied().unwrap_or(0) as u64;
        hash = mix(hash, low | high << 32);
    }
    hash
}

pub fn mix(hash: u64, word: u64) -> u64 {
    let mixed = (hash ^ word).wrapping_mul(0x9FB2_1C65_1E98_DF25);
    mixed ^ (mixed >> 32)
}
