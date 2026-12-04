//! 군의 자가 대국의 Rust 쪽 (ADR-0012). Python 에서는 `native/` 로만 쓴다.

mod alphabeta;
mod cache;
mod gumbel;
mod player;
mod rules;

use std::sync::Arc;

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use gumbel::{GumbelSettings, Played};
use rules::{Move, Ray, Side, Source, Tower, Variant};

/// 지나온 국면 하나: 칸마다의 탑 뒤에 손패 칸(있으면 선수, 후수), 차례(선수 0, 후수 1), `ply`.
type PathNode = (Vec<Tower>, Side, u32);

fn refused(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// 실수와 정수 배열을 있는 그대로의 바이트로.
fn to_bytes<'py, T: Copy>(py: Python<'py>, values: &[T]) -> Bound<'py, PyBytes> {
    let size = std::mem::size_of_val(values);
    // SAFETY: `T` 는 f32·f64·u32·u8 뿐이라 빈틈(padding)이 없고, 길이는 바이트 수다.
    PyBytes::new(py, unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size) })
}

/// 변형 하나의 규칙. 사거리 표와 설정은 Python 이 넘긴다.
#[pyclass(frozen, module = "gungi_rust")]
struct Rules(Arc<rules::Rules>);

#[pymethods]
impl Rules {
    #[new]
    #[pyo3(signature = (
        *, width, height, max_tier, move_limit, repetition_limit, movement, marshal, plane_tiers,
        hand_kinds, hand_counts
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        width: usize,
        height: usize,
        max_tier: usize,
        move_limit: u32,
        repetition_limit: u32,
        movement: Vec<Vec<(i32, i32, Option<u32>)>>,
        marshal: usize,
        plane_tiers: usize,
        hand_kinds: Vec<usize>,
        hand_counts: Vec<u32>,
    ) -> PyResult<Rules> {
        let rays = |rays: Vec<(i32, i32, Option<u32>)>| {
            rays.into_iter()
                .map(|(column_step, row_step, reach)| Ray { column_step, row_step, reach })
                .collect()
        };
        let variant = Variant {
            width,
            height,
            max_tier,
            move_limit,
            repetition_limit,
            movement: movement.into_iter().map(rays).collect(),
            marshal,
            plane_tiers,
            hand_kinds,
            hand_counts,
        };
        rules::Rules::new(&variant).map(|rules| Rules(Arc::new(rules))).map_err(refused)
    }

    /// `path` 의 마지막 국면: (앞선 출현 횟수, (이긴 쪽, 사유), 합법수). 비교 테스트가 쓴다.
    /// 합법수의 출발은 판의 칸 번호이고, 손패의 놓기는 `칸 수 + 손패 종류의 번호`다.
    #[allow(clippy::type_complexity)]
    fn evaluate(
        &self,
        path: Vec<PathNode>,
    ) -> PyResult<(u32, Option<(Option<Side>, usize)>, Vec<(u16, u16, bool)>)> {
        let played = self.played(&path)?;
        let (node, board) = played.last();
        let mut moves = Vec::new();
        let earlier = node.earlier_occurrences;
        let ending = self.0.evaluate(board, node.side, node.ply, earlier, &mut moves);
        let moves = moves
            .into_iter()
            .map(|Move { source, target, stack }| {
                let source = match source {
                    Source::Square(square) => square,
                    Source::Hand(index) => self.0.squares as u16 + index as u16,
                };
                (source, target, stack)
            })
            .collect();
        Ok((earlier, ending.map(|ending| (ending.winner, ending.reason as usize)), moves))
    }

    /// 탐색 AI(`eval.alphabeta`): `path` 의 마지막 국면에서 `depth` 수까지 본 최고 점수의 수들의
    /// 번호. `evaluate` 가 내는 합법수의 순서이고 끝난 국면이면 비어 있다. `values` 는 말 종류의
    /// 번호마다의 가치다. 계산하는 동안 GIL 을 놓는다.
    fn best_moves(
        &self,
        py: Python<'_>,
        path: Vec<PathNode>,
        depth: usize,
        values: Vec<f64>,
    ) -> PyResult<Vec<usize>> {
        if depth == 0 {
            return Err(refused("깊이는 1 이상이다".into()));
        }
        if values.len() != self.0.kinds {
            return Err(refused(format!(
                "말 가치는 말 종류마다 하나다: {} 개를 받았고 종류는 {} 개다",
                values.len(),
                self.0.kinds
            )));
        }
        let played = self.played(&path)?;
        let rules = self.0.clone();
        Ok(py.detach(move || alphabeta::best_moves(&rules, played, depth, &values)))
    }

    /// `path` 의 마지막 국면의 신경망 입력. 비교 테스트가 쓴다.
    fn encode<'py>(&self, py: Python<'py>, path: Vec<PathNode>) -> PyResult<Bound<'py, PyBytes>> {
        let played = self.played(&path)?;
        let (node, board) = played.last();
        let mut tensor = vec![0.0; self.0.input_size()];
        self.0.encode(board, node.side, node.ply, node.earlier_occurrences, &mut tensor);
        Ok(to_bytes(py, &tensor))
    }

    /// `side` 가 둔 합법수의 판. 합법수인지 보지 않는다. 비교 테스트가 쓴다. 출발은 `evaluate` 와
    /// 같은 번호다.
    fn apply(
        &self,
        board: Vec<Tower>,
        side: Side,
        played: (u16, u16, bool),
    ) -> PyResult<Vec<Tower>> {
        let (source, target, stack) = played;
        let squares = self.0.squares;
        self.0.check_cells(&board).map_err(refused)?;
        let from = source as usize;
        if side > 1 || target as usize >= squares || from >= squares + self.0.hand_kinds.len() {
            return Err(refused("판 밖의 칸이다".into()));
        }
        let source = if from < squares {
            if board[from] == 0 {
                return Err(refused("출발 칸이 비어 있다".into()));
            }
            Source::Square(source)
        } else {
            let index = from - squares;
            if self.0.hand_left(board[squares + side as usize], index) == 0 {
                return Err(refused("손패에 없는 말이다".into()));
            }
            Source::Hand(index as u8)
        };
        let mut board = board;
        self.0.apply(&mut board, side, Move { source, target, stack });
        Ok(board)
    }
}

impl Rules {
    fn check(&self, path: &[PathNode]) -> PyResult<()> {
        if path.is_empty() {
            return Err(refused("국면이 하나도 없다".into()));
        }
        if path.iter().any(|(board, side, _)| board.len() != self.0.cells || *side > 1) {
            return Err(refused("판의 칸 수나 차례가 맞지 않는다".into()));
        }
        for (board, _, _) in path {
            self.0.check_cells(board).map_err(refused)?;
        }
        Ok(())
    }

    fn played(&self, path: &[PathNode]) -> PyResult<Played> {
        self.check(path)?;
        let mut played = Played::new(self.0.cells);
        for (board, side, ply) in path {
            played.push(board, *side, *ply);
        }
        Ok(played)
    }
}

/// 끝난 대국 하나: (번호, 행동 인덱스들, (이긴 쪽, 사유), 입력, 마스크, 정책, 탐색 가치, 놀란 정도,
/// 루트 Q, 방문 수, 수마다의 합법수 수). 뒤의 여덟은 배열의 바이트다.
type FinishedGame<'py> = (
    usize,
    Vec<u32>,
    (Option<Side>, usize),
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
    Bound<'py, PyBytes>,
);

/// 자가 대국 여러 판. 계산하는 동안 GIL 을 놓는다.
#[pyclass(module = "gungi_rust")]
struct Player {
    rules: Arc<rules::Rules>,
    player: player::Player,
}

#[pymethods]
impl Player {
    #[new]
    #[pyo3(signature = (
        rules, *, simulations, considered, c_visit, c_scale, gumbel_scale, cache_capacity
    ))]
    fn new(
        rules: &Rules,
        simulations: usize,
        considered: usize,
        c_visit: f64,
        c_scale: f64,
        gumbel_scale: f64,
        cache_capacity: usize,
    ) -> PyResult<Player> {
        if simulations == 0 || considered == 0 {
            return Err(refused("탐색 횟수와 후보 수는 1 이상이다".into()));
        }
        let settings = GumbelSettings { simulations, considered, c_visit, c_scale, gumbel_scale };
        let player = player::Player::new(rules.0.clone(), settings, cache_capacity);
        Ok(Player { rules: rules.0.clone(), player })
    }

    /// 대국 하나를 더한다. `path` 는 지나온 국면이고 새것이 뒤다. `run` 이 이어 간다.
    fn start(&mut self, number: usize, path: Vec<PathNode>) -> PyResult<()> {
        Rules(self.rules.clone()).check(&path)?;
        self.player.start(number, &path);
        Ok(())
    }

    /// 이어 갈 수 있는 대국을 모두 이어 간다. 노이즈가 모자라면 그 대국의 번호를 돌려준다.
    fn run(&mut self, py: Python<'_>) -> Option<usize> {
        let player = &mut self.player;
        py.detach(|| player.run())
    }

    /// `run` 이 돌려준 대국에 노이즈(float64)를 더 준다.
    fn feed(&mut self, py: Python<'_>, number: usize, noise: PyBuffer<f64>) -> PyResult<()> {
        self.player.feed(number, &noise.to_vec(py)?).map_err(refused)
    }

    /// 평가를 기다리는 대국의 수.
    #[getter]
    fn asking(&self) -> usize {
        self.player.asking()
    }

    /// 탐색이 물은 판의 수. 답 기억이 없으면 0 이다.
    #[getter]
    fn asked(&self) -> u64 {
        self.player.asked
    }

    /// 평가할 판들을 `out`(float32, 이어진 배열)에 채우고 그 수를 돌려준다.
    fn batch(&mut self, py: Python<'_>, out: PyBuffer<f32>) -> PyResult<usize> {
        let cells = out
            .as_mut_slice(py)
            .ok_or_else(|| refused("쓸 수 있고 이어진 float32 배열이어야 한다".into()))?;
        // SAFETY: GIL 을 쥔 동안 이 배열을 보는 다른 코드는 없다.
        let out =
            unsafe { std::slice::from_raw_parts_mut(cells.as_ptr() as *mut f32, cells.len()) };
        self.player.batch(out).map_err(refused)
    }

    /// `batch` 의 답: 로짓 `(판, 행동)` 과 가치 `(판,)`. 둘 다 float32 의 이어진 배열이다.
    fn answer(
        &mut self,
        py: Python<'_>,
        logits: PyBuffer<f32>,
        values: PyBuffer<f32>,
    ) -> PyResult<()> {
        let actions = self.rules.action_space_size();
        let (Some(logit), Some(value)) = (logits.as_slice(py), values.as_slice(py)) else {
            return Err(refused("이어진 float32 배열이어야 한다".into()));
        };
        let rows = self.player.rows();
        if logit.len() != rows * actions || value.len() != rows {
            return Err(refused("답의 크기가 물은 판과 맞지 않는다".into()));
        }
        self.player.answer(|row, index| logit[row * actions + index].get(), |row| value[row].get());
        Ok(())
    }

    /// 앞서 부른 뒤로 끝난 대국들.
    fn take_finished<'py>(&mut self, py: Python<'py>) -> Vec<FinishedGame<'py>> {
        let finished = self.player.take_finished();
        finished
            .into_iter()
            .map(|game| {
                let record = &game.record;
                (
                    game.number,
                    game.actions,
                    (game.ending.winner, game.ending.reason as usize),
                    to_bytes(py, &record.boards),
                    to_bytes(py, &record.legal_masks),
                    to_bytes(py, &record.policies),
                    to_bytes(py, &record.search_values),
                    to_bytes(py, &record.surprises),
                    to_bytes(py, &record.root_values),
                    to_bytes(py, &record.visits),
                    to_bytes(py, &record.visit_counts),
                )
            })
            .collect()
    }
}

/// `ai.gumbel.numpy_sum` 과 비교하는 테스트가 쓴다.
#[pyfunction]
fn numpy_sum(values: Vec<f64>) -> f64 {
    gumbel::numpy_sum(&values)
}

#[pymodule]
fn gungi_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Rules>()?;
    module.add_class::<Player>()?;
    module.add_function(wrap_pyfunction!(numpy_sum, module)?)
}
