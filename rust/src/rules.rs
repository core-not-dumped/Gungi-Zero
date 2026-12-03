//! 군의의 규칙과 신경망 입력. `engine/rules.py` 와 `games/mini_gungi.py` 를 그대로 옮긴 것이다.
//!
//! 규칙을 바꿀 때는 Python 과 함께 고친다. 사거리 표와 변형 설정은 Python 이 넘긴다 (ADR-0012).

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

/// 수가 어디에서 오는지. 손패 놓기(新)가 생기면 종류를 더한다 (ADR-0012).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Square(u16),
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
    /// 말 종류마다의 길. 종류의 번호는 텐서 평면의 순서(`PLANE_KINDS`)다.
    pub movement: Vec<Vec<Ray>>,
    pub marshal: usize,
    /// 텐서 평면이 나누는 단의 수.
    pub plane_tiers: usize,
}

pub struct Rules {
    pub squares: usize,
    max_tier: usize,
    move_limit: u32,
    repetition_limit: u32,
    kinds: usize,
    marshal: usize,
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
        let mut rules = Rules {
            squares,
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
        for &tower in board {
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
            return Some(Ending {
                winner: Some(opponent(side)),
                reason: EndReason::NoLegalMoves,
            });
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
        for (square, &tower) in board.iter().enumerate() {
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
            && (0..height).all(|tier| (1..=self.kinds * 2).contains(&(piece_at(tower, tier) as usize)))
    }

    /// 합법수를 둔 판을 `board` 에 남긴다. 합법수인지 다시 보지 않는다.
    pub fn apply(&self, board: &mut [Tower], played: Move) {
        let Source::Square(source) = played.source;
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

    pub fn action_space_size(&self) -> usize {
        2 * self.squares * self.squares
    }

    pub fn action_index(&self, played: Move) -> usize {
        let Source::Square(source) = played.source;
        let pair = source as usize * self.squares + played.target as usize;
        played.stack as usize * self.squares * self.squares + pair
    }

    /// 정규형 프레임의 행동 인덱스. 후수 차례면 두 칸을 180° 돌린다.
    pub fn canonical_action_index(&self, side: Side, played: Move) -> usize {
        if side == FIRST {
            return self.action_index(played);
        }
        let Source::Square(source) = played.source;
        let last = self.squares as u16 - 1;
        self.action_index(Move {
            source: Source::Square(last - source),
            target: last - played.target,
            stack: played.stack,
        })
    }

    pub fn planes(&self) -> usize {
        2 * self.kinds * self.plane_tiers + 2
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
        for (square, &tower) in board.iter().enumerate() {
            let seen_at = if side == SECOND { squares - 1 - square } else { square };
            for tier in 0..height(tower) {
                let piece = piece_at(tower, tier);
                let owner = (owner_of(piece) != side) as usize;
                let plane = (owner * self.kinds + kind_of(piece)) * self.plane_tiers + tier;
                out[plane * squares + seen_at] = 1.0;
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
        // 주인을 바꾸는 것은 말 번호에서 1 을 더하거나 빼는 것이다.
        out.extend(board.iter().rev().map(|&tower| {
            let mut swapped = 0;
            for tier in 0..height(tower) {
                let piece = piece_at(tower, tier);
                let swapped_piece = ((piece - 1) ^ 1) + 1;
                swapped |= (swapped_piece as u32) << (PIECE_BITS * tier as u32);
            }
            swapped
        }));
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
