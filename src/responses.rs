use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};

fn text<'a>(item: &'a Value, key: &str) -> Result<&'a str> {
    item[key]
        .as_str()
        .with_context(|| format!("expected string for {key}"))
}

fn content(value: &Value) -> Result<Value> {
    if value.is_string() {
        return Ok(value.clone());
    }
    let mut parts = Vec::new();
    for part in value.as_array().context("expected text or content array")? {
        parts.push(match text(part, "type")? {
            "input_text" | "output_text" | "text" => {
                json!({"type":"text","text":text(part,"text")?})
            }
            "input_image" => {
                json!({"type":"image_url","image_url":{"url":text(part,"image_url")?}})
            }
            other => bail!("unsupported content type {other}"),
        });
    }
    if parts.iter().all(|p| p["type"] == "text") {
        Ok(json!(
            parts
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<String>()
        ))
    } else {
        Ok(Value::Array(parts))
    }
}

/// AndroidHarness sends the previous turns inline with store=false, including tool results.
pub fn chat_request(mut request: Value) -> Result<Value> {
    ensure!(request.is_object(), "expected a Responses request object");
    ensure!(
        request["previous_response_id"].is_null() && request["store"] != true,
        "send the input history with store=false; stored responses are unavailable"
    );
    ensure!(
        request["text"]["format"].is_null() || request["text"]["format"]["type"] == "text",
        "unsupported Responses text format"
    );
    let mut messages = Vec::new();
    if let Some(instructions) = request["instructions"].as_str().filter(|s| !s.is_empty()) {
        messages.push(json!({"role":"system","content":instructions}));
    }
    let mut pending_reason = String::new();
    if let Some(input) = request["input"].as_str() {
        messages.push(json!({"role":"user","content":input}));
    } else {
        for item in request["input"]
            .as_array()
            .context("expected input text or list")?
        {
            match item["type"].as_str().unwrap_or("message") {
                "message" => {
                    let role = match text(item, "role")? {
                        "developer" | "system" => "system",
                        "user" => "user",
                        "assistant" => "assistant",
                        other => bail!("unsupported message role {other}"),
                    };
                    let mut msg = json!({"role":role,"content":content(&item["content"])?});
                    if role == "assistant" && !pending_reason.is_empty() {
                        msg["reasoning_content"] = json!(std::mem::take(&mut pending_reason));
                    } else {
                        pending_reason.clear();
                    }
                    messages.push(msg);
                }
                "reasoning" => {
                    // The app replays the item from output_item.done verbatim on its next turn.
                    let parts = item["content"]
                        .as_array()
                        .filter(|p| !p.is_empty())
                        .or(item["summary"].as_array());
                    if let Some(parts) = parts {
                        for part in parts {
                            pending_reason.push_str(text(part, "text")?);
                        }
                    }
                }
                "function_call" => {
                    let call = json!({"id":text(item,"call_id")?,"type":"function","function":{
                        "name":text(item,"name")?,"arguments":text(item,"arguments")?}});
                    if messages.last().is_none_or(|m| m["role"] != "assistant")
                        || !pending_reason.is_empty()
                    {
                        let mut msg = json!({"role":"assistant","content":""});
                        if !pending_reason.is_empty() {
                            msg["reasoning_content"] = json!(std::mem::take(&mut pending_reason));
                        }
                        messages.push(msg);
                    }
                    let msg = messages.last_mut().unwrap();
                    if msg["tool_calls"].is_null() {
                        msg["tool_calls"] = json!([]);
                    }
                    msg["tool_calls"].as_array_mut().unwrap().push(call);
                }
                "function_call_output" => {
                    messages.push(json!({"role":"tool","tool_call_id":text(item,"call_id")?,"content":content(&item["output"])?}));
                    pending_reason.clear();
                }
                other => bail!("unsupported Responses input item {other}"),
            }
        }
    }
    ensure!(!messages.is_empty(), "empty Responses input");
    request["messages"] = Value::Array(messages);
    if !request["max_output_tokens"].is_null() {
        request["max_completion_tokens"] = request["max_output_tokens"].take();
    }
    if !request["tools"].is_null() {
        let mut tools = Vec::new();
        for tool in request["tools"]
            .as_array()
            .context("tools must be an array")?
        {
            ensure!(
                tool["type"] == "function",
                "only function tools are supported"
            );
            let mut function = tool.clone();
            function.as_object_mut().unwrap().remove("type");
            text(&function, "name")?;
            tools.push(json!({"type":"function","function":function}));
        }
        request["tools"] = Value::Array(tools);
    }
    request.as_object_mut().unwrap().remove("input");
    Ok(request)
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Kind {
    Reasoning,
    Message,
}

/// Both SSE and the JSON response are built from the same ordered output items.
pub struct Output {
    id: String,
    model: String,
    created: u64,
    seq: usize,
    items: Vec<Value>,
    open: Option<(Kind, String)>,
}
impl Output {
    pub fn new(id: &str, model: &str, created: u64) -> Self {
        Self {
            id: id.into(),
            model: model.into(),
            created,
            seq: 0,
            items: vec![],
            open: None,
        }
    }
    fn response(&self, status: &str) -> Value {
        json!({"id":self.id,"object":"response","created_at":self.created,"model":self.model,
            "status":status,"store":false,"output":self.items,"error":null,"incomplete_details":null,"usage":null})
    }
    pub fn event(&mut self, ty: &str, mut body: Value) -> Value {
        body["type"] = json!(ty);
        body["sequence_number"] = json!(self.seq);
        self.seq += 1;
        body
    }
    pub fn created(&mut self) -> Value {
        self.event(
            "response.created",
            json!({"response":self.response("in_progress")}),
        )
    }
    fn text_item(&self, kind: Kind, status: &str, part: Option<Value>) -> Value {
        let index = self.items.len();
        let parts: Vec<_> = part.into_iter().collect();
        match kind {
            Kind::Reasoning => {
                json!({"id":format!("rs_{}_{index}",self.id),"type":"reasoning","status":status,"summary":parts})
            }
            Kind::Message => {
                json!({"id":format!("msg_{}_{index}",self.id),"type":"message","role":"assistant","status":status,"content":parts})
            }
        }
    }
    fn part(kind: Kind, value: &str) -> Value {
        match kind {
            Kind::Reasoning => json!({"type":"summary_text","text":value}),
            Kind::Message => json!({"type":"output_text","text":value,"annotations":[]}),
        }
    }
    fn text_event(&mut self, ty: &str, kind: Kind, id: &Value, mut body: Value) -> Value {
        body["item_id"] = id.clone();
        body["output_index"] = json!(self.items.len());
        body[match kind {
            Kind::Reasoning => "summary_index",
            Kind::Message => "content_index",
        }] = json!(0);
        self.event(ty, body)
    }
    fn close(&mut self, events: &mut Vec<Value>, status: &str) {
        let Some((kind, value)) = self.open.take() else {
            return;
        };
        let part = Self::part(kind, &value);
        let item = self.text_item(kind, status, Some(part.clone()));
        let (text_done, part_done) = match kind {
            Kind::Reasoning => (
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
            ),
            Kind::Message => ("response.output_text.done", "response.content_part.done"),
        };
        events.push(self.text_event(text_done, kind, &item["id"], json!({"text":value})));
        events.push(self.text_event(part_done, kind, &item["id"], json!({"part":part})));
        events.push(self.event(
            "response.output_item.done",
            json!({"output_index":self.items.len(),"item":item}),
        ));
        self.items.push(item);
    }
    pub fn push(&mut self, delta: &Value) -> Vec<Value> {
        let mut events = Vec::new();
        for (key, kind) in [
            ("reasoning_content", Kind::Reasoning),
            ("content", Kind::Message),
        ] {
            let Some(value) = delta[key].as_str().filter(|s| !s.is_empty()) else {
                continue;
            };
            let (part_added, delta_type) = match kind {
                Kind::Reasoning => (
                    "response.reasoning_summary_part.added",
                    "response.reasoning_summary_text.delta",
                ),
                Kind::Message => ("response.content_part.added", "response.output_text.delta"),
            };
            if self.open.as_ref().is_none_or(|(k, _)| *k != kind) {
                self.close(&mut events, "completed");
                let item = self.text_item(kind, "in_progress", None);
                events.push(self.event(
                    "response.output_item.added",
                    json!({"output_index":self.items.len(),"item":item}),
                ));
                events.push(self.text_event(
                    part_added,
                    kind,
                    &item["id"],
                    json!({"part":Self::part(kind,"")}),
                ));
                self.open = Some((kind, String::new()));
            }
            self.open.as_mut().unwrap().1.push_str(value);
            let id = self.text_item(kind, "in_progress", None)["id"].take();
            events.push(self.text_event(delta_type, kind, &id, json!({"delta":value})));
        }
        if let Some(calls) = delta["tool_calls"].as_array() {
            self.close(&mut events, "completed");
            for call in calls {
                let index = self.items.len();
                let id = format!("fc_{}_{index}", self.id);
                let mut item = json!({"type":"function_call","status":"in_progress","id":id,
                    "call_id":format!("call_{}_{index}",self.id),"name":call["function"]["name"],"arguments":""});
                events.push(self.event(
                    "response.output_item.added",
                    json!({"output_index":index,"item":item}),
                ));
                let args = &call["function"]["arguments"];
                events.push(self.event(
                    "response.function_call_arguments.delta",
                    json!({"output_index":index,"item_id":id,"delta":args}),
                ));
                events.push(self.event(
                    "response.function_call_arguments.done",
                    json!({"output_index":index,"item_id":id,"arguments":args}),
                ));
                item["arguments"] = args.clone();
                item["status"] = json!("completed");
                events.push(self.event(
                    "response.output_item.done",
                    json!({"output_index":index,"item":item}),
                ));
                self.items.push(item);
            }
        }
        events
    }
    pub fn finish(&mut self, reason: &str, counts: &Value) -> (Vec<Value>, Value) {
        let mut events = Vec::new();
        let status = if reason == "length" {
            "incomplete"
        } else {
            "completed"
        };
        self.close(&mut events, status);
        let mut response = self.response(status);
        response["usage"] = json!({"input_tokens":counts["prompt_tokens"],"output_tokens":counts["completion_tokens"],
            "total_tokens":counts["total_tokens"],"output_tokens_details":counts["completion_tokens_details"]});
        if status == "incomplete" {
            response["incomplete_details"] = json!({"reason":"max_output_tokens"});
        }
        events.push(self.event(&format!("response.{status}"), json!({"response":response})));
        (events, response)
    }
    pub fn failed(&mut self, message: String) -> Value {
        let mut response = self.response("failed");
        response["error"] = json!({"code":"server_error","message":message});
        self.event("response.failed", json!({"response":response}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn app_request_preserves_effort_images_parallel_calls_and_results() {
        for (effort, budget) in [
            ("none", 0),
            ("low", 1024),
            ("medium", 4096),
            ("high", 8192),
            ("max", 16384),
        ] {
            let req=chat_request(json!({"model":"rabi-local","store":false,"stream":true,
                "instructions":"system", "max_output_tokens":32000,
                "reasoning":{"effort":effort,"summary":"auto"},"include":["reasoning.encrypted_content"],
                "tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],
                "input":[{"role":"user","content":[{"type":"input_text","text":"사진"},{"type":"input_image","image_url":"data:image/png;base64,AA=="}]},
                    {"type":"reasoning","summary":[{"type":"summary_text","text":"이전 문맥"}]},
                    {"role":"assistant","content":[{"type":"output_text","text":"확인합니다"}]},
                    {"type":"function_call","name":"lookup","call_id":"a","arguments":"{}"},
                    {"type":"function_call","name":"lookup","call_id":"b","arguments":"{}"},
                    {"type":"function_call_output","call_id":"a","output":"맑음"},
                    {"type":"function_call_output","call_id":"b","output":"흐림"},
                    {"role":"user","content":"결론은?"}]})).unwrap();
            assert_eq!(req["max_completion_tokens"], 32000);
            assert_eq!(req["tools"][0]["function"]["name"], "lookup");
            let m = req["messages"].as_array().unwrap();
            assert_eq!(m.len(), 6);
            assert_eq!(
                m[1]["content"][1]["image_url"]["url"],
                "data:image/png;base64,AA=="
            );
            assert_eq!(m[2]["reasoning_content"], "이전 문맥");
            assert_eq!(m[2]["tool_calls"].as_array().unwrap().len(), 2);
            assert_eq!(m[4]["tool_call_id"], "b");
            let opts = crate::reasoning::Options::read(&req, 262144).unwrap();
            assert_eq!(opts.budget_for(opts.max_new), budget);
        }
        assert!(chat_request(json!({"previous_response_id":"unknown","input":"hi"})).is_err());
        assert!(chat_request(json!({"store":true,"input":"hi"})).is_err());
    }
    #[test]
    fn android_sse_indices_call_ids_usage_and_replay_match_json() {
        let mut resp = Output::new("resp_test", "rabi-local", 10);
        let mut events = vec![resp.created()];
        events.extend(resp.push(&json!({"reasoning_content":"검토"})));
        events.extend(resp.push(&json!({"content":"답"})));
        events.extend(resp.push(&json!({"content":"변"})));
        events.extend(
            resp.push(&json!({"tool_calls":[{"function":{"name":"lookup","arguments":"{}"}}]})),
        );
        let counts = json!({"prompt_tokens":10,"completion_tokens":5,"total_tokens":15,
            "completion_tokens_details":{"reasoning_tokens":1}});
        let (end, response) = resp.finish("stop", &counts);
        events.extend(end);
        assert_eq!(response["output"][0]["summary"][0]["text"], "검토");
        assert_eq!(response["output"][1]["content"][0]["text"], "답변");
        assert_eq!(
            response["usage"]["output_tokens_details"]["reasoning_tokens"],
            1
        );
        assert_eq!(events.last().unwrap()["response"], response);
        for (seq, event) in events.iter().enumerate() {
            assert_eq!(event["sequence_number"], seq);
        }
        let call = &response["output"][2];
        let delta = events
            .iter()
            .find(|e| e["type"] == "response.function_call_arguments.delta")
            .unwrap();
        assert_eq!(delta["item_id"], call["id"]);
        assert_eq!(delta["output_index"], 2);
        let mut replay = response["output"].as_array().unwrap().clone();
        replay
            .push(json!({"type":"function_call_output","call_id":call["call_id"],"output":"완료"}));
        let req = chat_request(json!({"input":replay})).unwrap();
        assert_eq!(req["messages"][0]["reasoning_content"], "검토");
        assert_eq!(req["messages"][1]["tool_call_id"], call["call_id"]);
        let mut partial = Output::new("resp_cut", "rabi-local", 12);
        partial.push(&json!({"content":"일부"}));
        let (end, body) = partial.finish("length", &counts);
        assert_eq!(body["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(end.last().unwrap()["type"], "response.incomplete");
    }
}
