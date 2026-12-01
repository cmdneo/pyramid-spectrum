//! LRU cache of band frames computed on background threads from the raw data, with prefetch ahead of the playhead.
use crate::data::Dataset;
use std::{collections::{HashMap, HashSet, VecDeque}, sync::{Arc, Mutex}};

/// (dataset/ladder generation, band, frame); band == nb + 1 + b is the Gaussian level of row b.
pub type Key = (u64, usize, usize);

#[derive(Default)]
struct Cache {
    map: HashMap<Key, Arc<Vec<f32>>>,
    order: VecDeque<Key>,
    pending: HashSet<Key>,
}

#[derive(Clone, Default)]
pub struct Frames(Arc<Mutex<Cache>>);

const CAP: usize = 48;
const MAX_PENDING: usize = 3;

impl Frames {
    pub fn clear(&self) {
        *self.0.lock().unwrap() = Cache::default();
    }
    #[cfg(test)]
    pub fn busy(&self) -> bool {
        !self.0.lock().unwrap().pending.is_empty()
    }
    /// The frame if cached; otherwise starts computing it and returns None. `urgent` frames ignore the pending limit.
    pub fn get(&self, d: &Arc<Dataset>, key: Key, urgent: bool, ctx: &eframe::egui::Context) -> Option<Arc<Vec<f32>>> {
        let mut c = self.0.lock().unwrap();
        if let Some(f) = c.map.get(&key) {
            let f = f.clone();
            c.order.retain(|k| *k != key);
            c.order.push_back(key);
            return Some(f);
        }
        if c.pending.contains(&key) || (!urgent && c.pending.len() >= MAX_PENDING) {
            return None;
        }
        c.pending.insert(key);
        let (this, d, ctx) = (self.clone(), d.clone(), ctx.clone());
        std::thread::spawn(move || {
            let f = Arc::new(d.frame(key.1, key.2));
            let mut c = this.0.lock().unwrap();
            c.pending.remove(&key);
            c.map.insert(key, f);
            c.order.push_back(key);
            while c.order.len() > CAP {
                if let Some(old) = c.order.pop_front() {
                    c.map.remove(&old);
                }
            }
            ctx.request_repaint();
        });
        None
    }
}
