//! 자가 대국 여러 판을 함께 진행한다. `ai/self_play.py` 의 대국 하나와 `ai/batched.py` 의
//! `run_batched` 를 옮긴 것이다. 판을 묶는 순서와 답 기억이 잊는 순서까지 Python 과 같다.

use std::collections::VecDeque;
use std::sync::Arc;

use crate::cache::{Cache, Key, KeyMap};
use crate::gumbel::{GumbelSettings, Played, Reached, Tree};
use crate::rules::{Ending, Move, Rules, Side, Tower};

/// 끝난 대국 하나와 수마다의 기록. 실수와 마스크는 수 순서로 이어 붙였다.
pub struct Finished {
    pub number: usize,
    /// 둔 수의 행동 인덱스. 정규형이 아니라 원래 프레임이다.
    pub actions: Vec<u32>,
    pub ending: Ending,
    pub record: Record,
}

#[derive(Default)]
pub struct Record {
    pub boards: Vec<f32>,
    pub legal_masks: Vec<u8>,
    pub policies: Vec<f32>,
    pub search_values: Vec<f64>,
    pub surprises: Vec<f64>,
    pub root_values: Vec<f64>,
    /// 합법수마다의 방문 수. 수마다 `visit_counts` 개씩이다.
    pub visits: Vec<u32>,
    pub visit_counts: Vec<u32>,
}

enum Phase {
    /// 다음 수를 탐색하려는 국면에 있다.
    Begin,
    /// 루트의 답을 기다린다.
    Root,
    /// 루트를 펼쳤다. Gumbel 노이즈가 있으면 탐색을 시작한다.
    Noise,
    /// 다음에 할 탐색의 번호.
    Simulate(usize),
    /// 탐색 하나가 닿은 새 국면의 답을 기다린다.
    Leaf(usize),
}

struct Task {
    number: usize,
    played: Played,
    tree: Tree,
    phase: Phase,
    actions: Vec<u32>,
    record: Record,
    noise: Vec<f64>,
    noise_used: usize,
    /// 기다리는 국면의 합법수의 정규형 행동 인덱스.
    asked_indices: Vec<u32>,
    answer: Vec<f32>,
    moves: Vec<Move>,
    key: Vec<u32>,
}

struct Ask {
    task: Box<Task>,
    key: Option<Key>,
    /// 묶음에서 이 판의 자리.
    row: usize,
}

enum Advanced {
    Asks,
    NeedsNoise,
    Finished(Ending),
}

pub struct Player {
    rules: Arc<Rules>,
    settings: GumbelSettings,
    cache: Option<Cache>,
    /// 이어 갈 대국: (대국, 받은 답의 가치). 받은 로짓은 대국의 `answer` 에 있다.
    pending: VecDeque<(Box<Task>, Option<f32>)>,
    asking: Vec<Ask>,
    finished: Vec<Finished>,
    /// 마지막 묶음의 판 수.
    rows: usize,
    /// 탐색이 물은 판의 수. 답 기억이 답한 것을 포함한다.
    pub asked: u64,
}

impl Player {
    pub fn new(rules: Arc<Rules>, settings: GumbelSettings, cache_capacity: usize) -> Player {
        Player {
            rules,
            settings,
            cache: (cache_capacity > 0).then(|| Cache::new(cache_capacity)),
            pending: VecDeque::new(),
            asking: Vec::new(),
            finished: Vec::new(),
            rows: 0,
            asked: 0,
        }
    }

    /// 대국 하나를 더한다. `path` 는 지나온 국면의 (판, 차례, `ply`) 이고 새것이 뒤다.
    pub fn start(&mut self, number: usize, path: &[(Vec<Tower>, Side, u32)]) {
        let mut played = Played::new(self.rules.squares);
        for (board, side, ply) in path {
            played.push(board, *side, *ply);
        }
        let task = Task {
            number,
            played,
            tree: Tree::new(&self.rules, self.settings),
            phase: Phase::Begin,
            actions: Vec::new(),
            record: Record::default(),
            noise: Vec::new(),
            noise_used: 0,
            asked_indices: Vec::new(),
            answer: Vec::new(),
            moves: Vec::new(),
            key: Vec::new(),
        };
        self.pending.push_back((Box::new(task), None));
    }

    /// 평가를 기다리는 대국의 수.
    pub fn asking(&self) -> usize {
        self.asking.len()
    }

    /// 받은 답으로 이어 갈 수 있는 대국을 차례로 이어 간다. 노이즈가 모자란 대국이 있으면 멈추고
    /// 그 번호를 돌려준다 — `feed` 뒤에 다시 부른다.
    pub fn run(&mut self) -> Option<usize> {
        while let Some((mut task, value)) = self.pending.pop_front() {
            match task.advance(&self.rules, &mut self.cache, &mut self.asked, value) {
                Advanced::Asks => {
                    let key = self.cache.is_some().then(|| Key::from(&task.key[..]));
                    self.asking.push(Ask { task, key, row: 0 });
                }
                Advanced::NeedsNoise => {
                    let number = task.number;
                    self.pending.push_front((task, None));
                    return Some(number);
                }
                Advanced::Finished(ending) => {
                    let Task { number, actions, record, .. } = *task;
                    self.finished.push(Finished { number, actions, ending, record });
                }
            }
        }
        None
    }

    /// `run` 이 돌려준 대국에 노이즈를 더 준다.
    pub fn feed(&mut self, number: usize, noise: &[f64]) -> Result<(), String> {
        match self.pending.front_mut() {
            Some((task, _)) if task.number == number => {
                task.noise.drain(..task.noise_used);
                task.noise_used = 0;
                task.noise.extend_from_slice(noise);
                Ok(())
            }
            _ => Err(format!("노이즈를 기다리는 대국이 아니다: {number}")),
        }
    }

    /// 평가할 판들을 `out` 에 차례로 채우고 그 수를 돌려준다. 겹친 판은 한 번만 넣는다(답 기억이
    /// 있을 때). `out` 은 기다리는 대국의 수만큼 들어가야 한다.
    pub fn batch(&mut self, out: &mut [f32]) -> Result<usize, String> {
        let size = self.rules.input_size();
        if out.len() < size * self.asking.len() {
            return Err("판을 담을 자리가 모자란다".into());
        }
        let mut rows: KeyMap<usize> = KeyMap::default();
        let mut count = 0;
        for ask in &mut self.asking {
            if let Some(key) = &ask.key {
                if let Some(&row) = rows.get(key) {
                    ask.row = row;
                    continue;
                }
                rows.insert(key.clone(), count);
            }
            ask.row = count;
            let (side, ply, earlier) = ask.task.tree.leaf_state();
            let target = &mut out[count * size..(count + 1) * size];
            self.rules.encode(ask.task.tree.leaf_board(), side, ply, earlier, target);
            count += 1;
        }
        self.rows = count;
        Ok(count)
    }

    /// 답을 기다리는 판의 수.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// `batch` 의 답을 넣는다. `logit(행, 행동 인덱스)` 와 `value(행)` 로 읽는다.
    pub fn answer(&mut self, logit: impl Fn(usize, usize) -> f32, value: impl Fn(usize) -> f32) {
        let mut remembered = 0;
        for mut ask in self.asking.drain(..) {
            let task = &mut ask.task;
            task.answer.clear();
            task.answer.extend(
                task.asked_indices.iter().map(|&index| logit(ask.row, index as usize)),
            );
            let value = value(ask.row);
            if let (Some(cache), Some(key)) = (&mut self.cache, ask.key) {
                self.asked += 1;
                // 겹친 판은 처음 나온 자리가 새 행이다. 그 순서로 한 번씩 기억한다.
                if ask.row == remembered {
                    let pairs = task.asked_indices.iter().copied();
                    let pairs = pairs.zip(task.answer.iter().copied()).collect();
                    cache.remember(key, pairs, value);
                    remembered += 1;
                }
            }
            self.pending.push_back((ask.task, Some(value)));
        }
    }

    pub fn take_finished(&mut self) -> Vec<Finished> {
        std::mem::take(&mut self.finished)
    }
}

impl Task {
    /// 신경망의 답이 필요할 때까지 이어 간다. `value` 는 기다리던 답의 가치다.
    fn advance(
        &mut self,
        rules: &Rules,
        cache: &mut Option<Cache>,
        asked: &mut u64,
        mut value: Option<f32>,
    ) -> Advanced {
        loop {
            match self.phase {
                Phase::Begin => {
                    let (node, board) = self.played.last();
                    let (side, ply, earlier) = (node.side, node.ply, node.earlier_occurrences);
                    let ending = rules.evaluate(board, side, ply, earlier, &mut self.moves);
                    if let Some(ending) = ending {
                        return Advanced::Finished(ending);
                    }
                    self.tree.begin(node, board, &self.moves);
                    self.phase = Phase::Root;
                    value = self.ask(rules, cache, asked);
                    if value.is_none() {
                        return Advanced::Asks;
                    }
                }
                Phase::Root => {
                    let answer = value.take().expect("루트의 답이 있다");
                    self.tree.answer(&self.answer, answer as f64);
                    self.phase = Phase::Noise;
                }
                Phase::Noise => {
                    let count = self.tree.root_moves().len();
                    if self.tree.needs_noise() {
                        if self.noise.len() - self.noise_used < count {
                            return Advanced::NeedsNoise;
                        }
                        let drawn = &self.noise[self.noise_used..self.noise_used + count];
                        self.tree.prepare_root(drawn);
                        self.noise_used += count;
                    } else {
                        self.tree.prepare_root(&[]);
                    }
                    self.phase = Phase::Simulate(0);
                }
                Phase::Simulate(number) => {
                    if number == self.tree.simulations() {
                        self.play(rules);
                        self.phase = Phase::Begin;
                        continue;
                    }
                    match self.tree.descend(rules, &self.played, number) {
                        Reached::Ended => self.phase = Phase::Simulate(number + 1),
                        Reached::Asks => {
                            self.phase = Phase::Leaf(number);
                            value = self.ask(rules, cache, asked);
                            if value.is_none() {
                                return Advanced::Asks;
                            }
                        }
                    }
                }
                Phase::Leaf(number) => {
                    let answer = value.take().expect("기다리던 답이 있다");
                    self.tree.answer(&self.answer, answer as f64);
                    self.tree.backup_leaf();
                    self.phase = Phase::Simulate(number + 1);
                }
            }
        }
    }

    /// 기다리는 국면을 묻는다. 기억하는 판이면 로짓을 `answer` 에 채우고 가치를 돌려준다.
    fn ask(&mut self, rules: &Rules, cache: &mut Option<Cache>, asked: &mut u64) -> Option<f32> {
        let (side, ply, earlier) = self.tree.leaf_state();
        self.asked_indices.clear();
        for &played in self.tree.leaf_moves() {
            self.asked_indices.push(rules.canonical_action_index(side, played) as u32);
        }
        let cache = cache.as_mut()?;
        self.key.clear();
        rules.seen_towers(self.tree.leaf_board(), side, &mut self.key);
        self.key.push(earlier);
        self.key.push(ply);
        let value = cache.recall(&self.key, &self.asked_indices, &mut self.answer)?;
        *asked += 1;
        Some(value)
    }

    /// 탐색이 고른 수를 두고 그 수의 기록을 남긴다.
    fn play(&mut self, rules: &Rules) {
        let found = self.tree.result();
        let (node, board) = self.played.last();
        let moves = self.tree.root_moves();
        let record = &mut self.record;

        let input = record.boards.len();
        record.boards.resize(input + rules.input_size(), 0.0);
        rules.encode(
            board,
            node.side,
            node.ply,
            node.earlier_occurrences,
            &mut record.boards[input..],
        );
        let actions = rules.action_space_size();
        let first = record.policies.len();
        record.policies.resize(first + actions, 0.0);
        record.legal_masks.resize(first + actions, 0);
        for (&played, &share) in moves.iter().zip(&found.improved) {
            let index = first + rules.canonical_action_index(node.side, played);
            record.policies[index] = share as f32;
            record.legal_masks[index] = 1;
        }
        record.search_values.push(found.improved_value);
        record.surprises.push(found.surprise);
        record.root_values.push(found.value);
        record.visits.extend_from_slice(self.tree.root_visits());
        record.visit_counts.push(moves.len() as u32);

        let chosen = moves[found.chosen];
        self.actions.push(rules.action_index(chosen) as u32);
        let mut board = board.to_vec();
        rules.apply(&mut board, chosen);
        self.played.push(&board, 1 - node.side, node.ply + 1);
    }
}
