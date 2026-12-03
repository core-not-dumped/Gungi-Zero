//! 평가한 판의 답 기억 (`ai.batched.EvaluationCache`). 넘치면 가장 오래 쓰지 않은 판부터 잊는다.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use crate::rules::mix;

/// 둘 차례인 쪽이 본 판 + 앞선 출현 횟수 + `ply`. 신경망 입력이 같은 것과 같은 뜻이다.
pub type Key = Arc<[u32]>;

#[derive(Default)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = mix(self.0, u64::from_le_bytes(word));
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

pub type KeyMap<Value> = HashMap<Key, Value, BuildHasherDefault<KeyHasher>>;

const NONE: u32 = u32::MAX;

struct Entry {
    key: Key,
    /// 합법수의 (정규형 행동 인덱스, 로짓). 인덱스 순서다.
    logits: Box<[(u32, f32)]>,
    value: f32,
    older: u32,
    newer: u32,
}

pub struct Cache {
    capacity: usize,
    places: KeyMap<u32>,
    entries: Vec<Entry>,
    oldest: u32,
    newest: u32,
}

impl Cache {
    pub fn new(capacity: usize) -> Cache {
        Cache {
            capacity,
            places: KeyMap::default(),
            entries: Vec::new(),
            oldest: NONE,
            newest: NONE,
        }
    }

    /// 기억하는 판이면 `indices`(정규형 행동 인덱스) 순서의 로짓을 `out` 에 채우고 가치를 돌려준다.
    pub fn recall(&mut self, key: &[u32], indices: &[u32], out: &mut Vec<f32>) -> Option<f32> {
        let place = *self.places.get(key)?;
        self.unlink(place);
        self.link_newest(place);
        let entry = &self.entries[place as usize];
        out.clear();
        for index in indices {
            let found = entry
                .logits
                .binary_search_by_key(index, |pair| pair.0)
                .expect("같은 판에는 같은 합법수가 있다");
            out.push(entry.logits[found].1);
        }
        Some(entry.value)
    }

    /// 기억하지 않던 판을 기억한다.
    pub fn remember(&mut self, key: Key, mut logits: Vec<(u32, f32)>, value: f32) {
        logits.sort_unstable_by_key(|pair| pair.0);
        let entry = Entry {
            key: key.clone(),
            logits: logits.into_boxed_slice(),
            value,
            older: NONE,
            newer: NONE,
        };
        let place = if self.entries.len() < self.capacity {
            self.entries.push(entry);
            self.entries.len() as u32 - 1
        } else {
            // 가장 오래된 것의 자리를 새 판이 쓴다.
            let place = self.oldest;
            self.unlink(place);
            self.places.remove(&self.entries[place as usize].key);
            self.entries[place as usize] = entry;
            place
        };
        self.link_newest(place);
        self.places.insert(key, place);
    }

    fn unlink(&mut self, place: u32) {
        let Entry { older, newer, .. } = self.entries[place as usize];
        match older {
            NONE => self.oldest = newer,
            older => self.entries[older as usize].newer = newer,
        }
        match newer {
            NONE => self.newest = older,
            newer => self.entries[newer as usize].older = older,
        }
    }

    fn link_newest(&mut self, place: u32) {
        let newest = self.newest;
        let entry = &mut self.entries[place as usize];
        entry.older = newest;
        entry.newer = NONE;
        match newest {
            NONE => self.oldest = place,
            newest => self.entries[newest as usize].newer = place,
        }
        self.newest = place;
    }
}
