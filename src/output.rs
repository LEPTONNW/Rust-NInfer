use serde_json::{Value, json};
use std::collections::VecDeque;
/// Delay only a possible delimiter suffix; arbitrary UTF-8 and split token delimiters are valid.
pub struct Output {
    pending: String,
    thinking: bool,
    tool: bool,
    stops: Vec<String>,
    pub reasoning: String,
    pub answer: String,
    pub tools: Vec<Value>,
    pub stopped: bool,
}
impl Output {
    pub fn new(thinking: bool, stops: Vec<String>) -> Self {
        Self {
            pending: String::new(),
            thinking,
            tool: false,
            stops,
            reasoning: String::new(),
            answer: String::new(),
            tools: Vec::new(),
            stopped: false,
        }
    }
    pub fn push(&mut self, s: &str, finish: bool) -> VecDeque<Value> {
        self.pending.push_str(s);
        let mut events = VecDeque::new();
        loop {
            if self.tool {
                if let Some(end) = self.pending.find("</tool_call>") {
                    let text = self.pending[..end].to_owned();
                    self.pending.drain(..end + 12);
                    self.tool = false;
                    if let Some(call) = tool(&text, self.tools.len()) {
                        let mut event = call.clone();
                        event["index"] = json!(self.tools.len());
                        self.tools.push(call);
                        events.push_back(json!({"tool_calls":[event]}));
                    } else {
                        self.publish(&format!("<tool_call>{text}</tool_call>"), &mut events);
                    }
                    continue;
                }
                if finish {
                    let text = format!("<tool_call>{}", std::mem::take(&mut self.pending));
                    self.publish(&text, &mut events);
                }
                break;
            }
            let mut delimiters = vec!["<think>", "</think>", "<tool_call>"];
            delimiters.extend(self.stops.iter().map(String::as_str));
            let matched = delimiters
                .iter()
                .enumerate()
                .filter_map(|(i, d)| self.pending.find(d).map(|pos| (pos, i, d.len())))
                .min();
            if let Some((pos, i, len)) = matched {
                let prefix = self.pending[..pos].to_owned();
                self.pending.drain(..pos + len);
                self.publish(&prefix, &mut events);
                match i {
                    0 if !self.thinking => self.publish("<think>", &mut events),
                    0 => (),
                    1 => self.thinking = false,
                    2 => {
                        self.tool = true;
                        self.thinking = false
                    }
                    _ => {
                        self.pending.clear();
                        self.stopped = true;
                        break;
                    }
                }
                continue;
            }
            let keep = if finish {
                0
            } else {
                (1..=self
                    .pending
                    .len()
                    .min(delimiters.iter().map(|d| d.len()).max().unwrap_or(0)))
                    .rev()
                    .find(|n| {
                        self.pending
                            .get(self.pending.len() - n..)
                            .is_some_and(|suffix| delimiters.iter().any(|v| v.starts_with(suffix)))
                    })
                    .unwrap_or(0)
            };
            let end = self.pending.len() - keep;
            let text = self.pending.drain(..end).collect::<String>();
            self.publish(&text, &mut events);
            break;
        }
        events
    }
    fn publish(&mut self, text: &str, out: &mut VecDeque<Value>) {
        if text.is_empty() {
            return;
        }
        if self.thinking {
            self.reasoning.push_str(text);
            out.push_back(json!({"reasoning_content":text}));
        } else {
            self.answer.push_str(text);
            out.push_back(json!({"content":text}));
        }
    }
}
fn tool(raw: &str, index: usize) -> Option<Value> {
    let (name, body) = raw.trim().strip_prefix("<function=")?.split_once('>')?;
    let mut body = body.trim().strip_suffix("</function>")?.trim();
    if name.is_empty() {
        return None;
    }
    let mut args = serde_json::Map::new();
    while !body.is_empty() {
        let (key, rest) = body.strip_prefix("<parameter=")?.split_once('>')?;
        let (value, tail) = rest.split_once("</parameter>")?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        args.insert(
            key.to_owned(),
            serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.into())),
        );
        body = tail.trim();
    }
    Some(
        json!({"id":format!("call_{index}"),"type":"function","function":{"name":name,"arguments":Value::Object(args).to_string()}}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_content_is_available_as_stream_deltas_and_complete_message() {
        let mut out = Output::new(true, vec!["STOP".into()]);
        let mut events = Vec::new();
        for frag in [
            "검토</thi",
            "nk>답변<tool_",
            "call><function=write_file>",
            "<parameter=path>예시.txt</parameter></function></tool_call>ST",
            "OP숨김",
        ] {
            events.extend(out.push(frag, false));
        }
        events.extend(out.push("", true));
        assert!(out.stopped);
        assert_eq!(out.reasoning, "검토");
        assert_eq!(out.answer, "답변");
        assert_eq!(out.tools.len(), 1);
        assert_eq!(
            out.tools[0]["function"],
            json!({"name":"write_file","arguments":r#"{"path":"예시.txt"}"#})
        );
        assert_eq!(events.len(), 3);
        assert_eq!(events[0], json!({"reasoning_content":out.reasoning}));
        assert_eq!(events[1], json!({"content":out.answer}));
        assert_eq!(
            events[2]["tool_calls"][0]["function"],
            out.tools[0]["function"]
        );
    }
}
