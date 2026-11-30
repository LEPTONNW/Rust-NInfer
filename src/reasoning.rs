use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

// Native single-token delimiters in the supported Heretic container's tokenizer.
pub const OPEN: u32 = 248068;
pub const CLOSE: u32 = 248069;
const TOOL: u32 = 248058;
pub const LEVELS: [&str; 5] = ["off", "low", "medium", "high", "max"];

#[derive(Clone, Copy)]
pub struct Options {
    pub effort: &'static str,
    pub budget: usize,
    pub max_new: usize,
}
impl Options {
    pub fn read(req: &Value, context: usize) -> Result<Self> {
        let kwargs = &req["chat_template_kwargs"];
        let mut level = None;
        for field in [
            &req["reasoning_effort"],
            &kwargs["reasoning_effort"],
            &req["reasoning"]["effort"],
        ] {
            if field.is_null() {
                continue;
            }
            let value = match field
                .as_str()
                .context("reasoning_effort must be a string")?
            {
                "none" | "off" | "disabled" => 0,
                "minimal" | "min" | "low" => 1,
                "medium" => 2,
                "high" => 3,
                "xhigh" | "max" => 4,
                _ => bail!("reasoning_effort must be off, low, medium, high or max"),
            };
            ensure!(
                level
                    .replace(value)
                    .is_none_or(|previous| previous == value),
                "conflicting reasoning efforts"
            );
        }
        let mut enabled = None;
        for field in [
            &req["enable_thinking"],
            &kwargs["enable_thinking"],
            &req["reasoning"]["enabled"],
        ] {
            if field.is_null() {
                continue;
            }
            let value = field.as_bool().context("enable_thinking must be boolean")?;
            ensure!(
                enabled
                    .replace(value)
                    .is_none_or(|previous| previous == value),
                "conflicting enable_thinking"
            );
        }
        let level = level.unwrap_or(if enabled == Some(false) { 0 } else { 2 });
        ensure!(
            enabled.is_none_or(|on| on == (level != 0)),
            "reasoning_effort conflicts with enable_thinking"
        );
        let mut budget: usize = [0, 1024, 4096, 8192, 16384][level];
        if let Some(field) = req.get("reasoning_budget_tokens").filter(|v| !v.is_null()) {
            match field
                .as_i64()
                .context("reasoning_budget_tokens must be an integer")?
            {
                -1 => (),
                cap if cap >= 0 => budget = budget.min(cap as usize),
                _ => bail!("invalid reasoning budget"),
            }
        }
        let max_new = if let Some(v) = req.get("max_completion_tokens").filter(|v| !v.is_null()) {
            v.as_u64().context("invalid max_completion_tokens")? as usize
        } else if let Some(v) = req.get("max_tokens").filter(|v| !v.is_null()) {
            match v.as_i64().context("invalid max_tokens")? {
                -1 => context,
                n if n >= 0 => n as usize,
                _ => bail!("invalid max_tokens"),
            }
        } else {
            8192.max(budget + budget / 2 + 2)
        };
        Ok(Self {
            effort: ["none", "low", "medium", "high", "xhigh"][level],
            budget,
            max_new: max_new.min(context),
        })
    }
    pub fn budget_for(self, limit: usize) -> usize {
        // Short requests should still distinguish levels and leave room to answer.
        let share = match self.effort {
            "low" => limit / 4,
            "medium" => limit / 2,
            "high" => limit * 2 / 3,
            "xhigh" => limit * 3 / 4,
            _ => 0,
        };
        self.budget.min(share).min(limit.saturating_sub(2))
    }
}

pub struct Reasoning {
    active: bool,
    remaining: usize,
    awaiting_answer: bool,
    pub used: usize,
}
impl Reasoning {
    pub fn new(budget: usize) -> Self {
        Self {
            active: budget != 0,
            remaining: budget,
            awaiting_answer: false,
            used: 0,
        }
    }
    pub fn must_close(&self) -> bool {
        self.active && self.remaining == 0
    }
    pub fn blocked(&self, id: u32) -> bool {
        id == OPEN
            || (!self.active && id == CLOSE)
            || (self.awaiting_answer && matches!(id, 248044 | 248046))
    }
    pub fn answer_started(&mut self) {
        self.awaiting_answer = false;
    }
    pub fn accept(&mut self, sampled: u32) -> u32 {
        if !self.active {
            return sampled;
        }
        let id = if self.must_close() || matches!(sampled, 248044 | 248046) {
            CLOSE
        } else {
            sampled
        };
        if matches!(id, CLOSE | TOOL) {
            self.active = false;
            self.awaiting_answer = id == CLOSE;
        } else {
            self.used += 1;
            self.remaining -= 1;
        }
        id
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn levels_match_across_clients_and_scale_inside_short_outputs() {
        for (index, name) in LEVELS.iter().enumerate() {
            for req in [
                json!({"reasoning_effort":name}),
                json!({"reasoning":{"effort":name}}),
                json!({"chat_template_kwargs":{"reasoning_effort":name}}),
            ] {
                let o = Options::read(&req, 262144).unwrap();
                assert_eq!(o.budget_for(o.max_new), [0, 1024, 4096, 8192, 16384][index]);
                assert_eq!(o.budget_for(128), [0, 32, 64, 85, 96][index]);
                assert_eq!(o.budget_for(1), 0);
            }
        }
        let caps = Options::read(&json!({"max_tokens":-1,"reasoning_effort":"max","chat_template_kwargs":{"reasoning_effort":"xhigh"},"reasoning_budget_tokens":3}), 8000).unwrap();
        assert_eq!((caps.max_new, caps.budget_for(8000)), (8000, 3));
        assert!(
            Options::read(
                &json!({"reasoning_effort":"off","enable_thinking":true}),
                8000
            )
            .is_err()
        );
        assert!(Options::read(&json!({"reasoning_effort":"other"}), 8000).is_err());
    }

    #[test]
    fn budget_closes_reasoning_before_answer_in_the_same_committed_sequence() {
        let mut state = Reasoning::new(2);
        let tokens: Vec<_> = [10, 11, 12]
            .into_iter()
            .map(|id| state.accept(id))
            .collect();
        assert_eq!(tokens, [10, 11, CLOSE]);
        assert!(state.blocked(248046));
        assert!(state.blocked(248044));
        assert_eq!(state.accept(13), 13);
        state.answer_started();
        assert!(!state.blocked(248046));
        assert_eq!(state.accept(248046), 248046);
        assert_eq!(state.used, 2);
        for (candidate, expected) in [(CLOSE, CLOSE), (248046, CLOSE), (TOOL, TOOL)] {
            let mut state = Reasoning::new(8);
            assert_eq!(state.accept(candidate), expected);
            assert_eq!(state.accept(42), 42);
            assert_eq!(state.used, 0);
            assert!(state.blocked(OPEN));
        }
    }
}
