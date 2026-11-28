//! A thread that owns some state and runs jobs on it in order.
//!
//! GPU runtimes keep their current device per thread, so a backend and the
//! models allocated on it must stay on the thread that created them. A
//! [`Worker`] creates its state on its own thread and runs closures on it,
//! one at a time, in the order they were submitted; the caller gets each
//! result through a [`Pending`]. Several workers run concurrently, which is
//! how training uses several devices.
//!
//! A panic inside a job is caught and re-raised in the thread that waits for
//! its result.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

type Job<S> = Box<dyn FnOnce(&mut S) + Send>;

/// The result of a submitted job.
pub struct Pending<R>(Receiver<std::thread::Result<R>>);

impl<R> Pending<R> {
    /// Wait for the job; re-raises its panic.
    pub fn wait(self) -> R {
        match self.0.recv() {
            Ok(Ok(r)) => r,
            Ok(Err(payload)) => resume_unwind(payload),
            Err(_) => panic!("worker thread stopped before finishing a job"),
        }
    }
}

/// A thread that owns a state of type `S`.
pub struct Worker<S: 'static> {
    jobs: Option<Sender<Job<S>>>,
    thread: Option<JoinHandle<()>>,
}

/// The message of a panic payload.
pub fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

impl<S: 'static> Worker<S> {
    /// Start a thread named `name` whose state is made by `init` on that
    /// thread. Returns the error (or panic message) of `init`.
    pub fn spawn<F>(name: String, init: F) -> Result<Worker<S>, String>
    where
        F: FnOnce() -> Result<S, String> + Send + 'static,
    {
        let (jobs, rx) = channel::<Job<S>>();
        let (ready_tx, ready_rx) = channel::<Result<(), String>>();
        let thread = std::thread::Builder::new()
            .name(name.clone())
            .spawn(move || {
                let mut state = match catch_unwind(AssertUnwindSafe(init)) {
                    Ok(Ok(s)) => s,
                    Ok(Err(e)) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                    Err(p) => {
                        let _ = ready_tx.send(Err(panic_message(&*p)));
                        return;
                    }
                };
                let _ = ready_tx.send(Ok(()));
                drop(ready_tx);
                for job in rx {
                    job(&mut state);
                }
            })
            .map_err(|e| format!("cannot start thread {}: {}", name, e))?;
        let ready = ready_rx.recv().unwrap_or_else(|_| Err(format!("thread {} stopped while starting", name)));
        let w = Worker { jobs: Some(jobs), thread: Some(thread) };
        ready.map_err(|e| format!("{}: {}", name, e))?;
        Ok(w)
    }

    /// Queue `f`; it runs after every job submitted before it.
    pub fn submit<R, F>(&self, f: F) -> Pending<R>
    where
        R: Send + 'static,
        F: FnOnce(&mut S) -> R + Send + 'static,
    {
        let (tx, rx) = channel();
        let job: Job<S> = Box::new(move |s: &mut S| {
            let _ = tx.send(catch_unwind(AssertUnwindSafe(|| f(s))));
        });
        self.jobs.as_ref().expect("worker is stopping").send(job).expect("worker thread stopped");
        Pending(rx)
    }

    /// Run `f` and wait for its result.
    pub fn run<R, F>(&self, f: F) -> R
    where
        R: Send + 'static,
        F: FnOnce(&mut S) -> R + Send + 'static,
    {
        self.submit(f).wait()
    }
}

impl<S: 'static> Drop for Worker<S> {
    /// Finish the queued jobs, drop the state on its thread, and join it.
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_run_in_order_on_the_worker_thread() {
        let w = Worker::spawn("test".into(), || Ok(Vec::<usize>::new())).unwrap();
        let main = std::thread::current().id();
        let pending: Vec<_> = (0..10)
            .map(|i| {
                w.submit(move |v: &mut Vec<usize>| {
                    v.push(i);
                    (v.clone(), std::thread::current().id())
                })
            })
            .collect();
        for (i, p) in pending.into_iter().enumerate() {
            let (v, id) = p.wait();
            assert_eq!(v, (0..=i).collect::<Vec<_>>());
            assert_ne!(id, main);
        }
    }

    #[test]
    fn errors_and_panics_reach_the_caller() {
        let e = Worker::<()>::spawn("bad".into(), || Err("no device".into())).err().unwrap();
        assert!(e.contains("no device"), "{}", e);
        let e = Worker::<()>::spawn("bad".into(), || panic!("init failed")).err().unwrap();
        assert!(e.contains("init failed"), "{}", e);
        let w = Worker::spawn("ok".into(), || Ok(1u32)).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| w.run(|_: &mut u32| -> u32 { panic!("job failed") })));
        assert_eq!(panic_message(&*r.err().unwrap()), "job failed");
        // The worker keeps serving later jobs.
        assert_eq!(w.run(|s: &mut u32| *s + 1), 2);
    }
}
