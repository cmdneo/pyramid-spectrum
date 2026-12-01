//! Background area jobs (the pyramid over only the area's cells); starting a new job for an area cancels its stale one.
use crate::data::{Dataset, Rows, Spec};
use std::{collections::{HashMap, HashSet}, sync::{atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst}, mpsc, Arc}};

pub struct Jobs {
    gens: HashMap<u32, Arc<AtomicU64>>,
    pending: HashSet<u32>,
    tx: mpsc::Sender<(u32, u64, Spec)>,
    rx: mpsc::Receiver<(u32, u64, Spec)>,
}

impl Jobs {
    pub fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        Self { gens: HashMap::new(), pending: HashSet::new(), tx, rx }
    }
    pub fn busy(&self) -> bool {
        !self.pending.is_empty()
    }
    pub fn is_pending(&self, id: u32) -> bool {
        self.pending.contains(&id)
    }
    pub fn cancel(&mut self, id: u32) {
        if let Some(g) = self.gens.get(&id) {
            g.fetch_add(1, SeqCst);
        }
        self.pending.remove(&id);
    }
    /// Whole-domain band sizes (disk-cached); `progress` counts finished cell tiles.
    pub fn start_domain(&mut self, id: u32, d: &Arc<Dataset>, progress: Arc<AtomicUsize>, ctx: &eframe::egui::Context) {
        self.launch(id, d, ctx, move |d, _| Some(d.domain_frames(Some(&progress))));
    }
    pub fn start(&mut self, id: u32, d: &Arc<Dataset>, cells: Vec<u32>, ctx: &eframe::egui::Context) {
        self.launch(id, d, ctx, move |d, stale| d.area_frames(&cells, stale, None));
    }
    fn launch(&mut self, id: u32, d: &Arc<Dataset>, ctx: &eframe::egui::Context, work: impl FnOnce(&Dataset, &(dyn Fn() -> bool + Sync)) -> Option<Rows> + Send + 'static) {
        self.cancel(id);
        let g = self.gens.entry(id).or_default().clone();
        let gen_id = g.load(SeqCst);
        self.pending.insert(id);
        let (d, tx, ctx) = (d.clone(), self.tx.clone(), ctx.clone());
        std::thread::spawn(move || {
            let stale = || g.load(SeqCst) != gen_id;
            if let Some(f) = work(&d, &stale) {
                let _ = tx.send((id, gen_id, Spec::from_frames(&d, f)));
                ctx.request_repaint();
            }
        });
    }
    pub fn poll(&mut self) -> Vec<(u32, Spec)> {
        let mut out = vec![];
        while let Ok((id, g, s)) = self.rx.try_recv() {
            if self.gens.get(&id).is_some_and(|c| c.load(SeqCst) == g) {
                self.pending.remove(&id);
                out.push((id, s));
            }
        }
        out
    }
}
