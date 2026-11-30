use crate::{artifact::Artifact, vision::Picture};
use anyhow::{Context, Result, bail, ensure};
use minijinja::{Environment, Error, ErrorKind};
use serde::Serialize;
use serde_json::{Value, json};
use std::io::{self, Write};
use tokenizers::Tokenizer;

struct TemplateJson;
impl serde_json::ser::Formatter for TemplateJson {
    fn begin_array_value<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_key<W: Write + ?Sized>(&mut self, w: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { w.write_all(b", ") }
    }
    fn begin_object_value<W: Write + ?Sized>(&mut self, w: &mut W) -> io::Result<()> {
        w.write_all(b": ")
    }
}

pub struct Frontend {
    pub tokenizer: Tokenizer,
    env: Environment<'static>,
    image_id: u32,
}
pub struct Prompt {
    pub ids: Vec<u32>,
    pub positions: Vec<[u32; 3]>,
    pub images: Vec<(usize, Picture)>,
    pub next_position: u32,
    pub reasoning_budget: usize,
    pub limit: usize,
}
impl Frontend {
    pub fn new(a: &Artifact) -> Result<Self> {
        let tokenizer = Tokenizer::from_bytes(a.resource("text", "tokenizer.json")?)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            tokenizer.token_to_id("<think>") == Some(crate::reasoning::OPEN)
                && tokenizer.token_to_id("</think>") == Some(crate::reasoning::CLOSE),
            "unsupported reasoning delimiters in tokenizer"
        );
        let image_id = tokenizer
            .token_to_id("<|image_pad|>")
            .context("missing image placeholder")?;
        let mut env = Environment::new();
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_filter("tojson", |v: minijinja::Value| -> Result<String, Error> {
            let mut output = Vec::new();
            v.serialize(&mut serde_json::Serializer::with_formatter(
                &mut output,
                TemplateJson,
            ))
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
            Ok(String::from_utf8(output).expect("JSON is UTF-8"))
        });
        env.add_function("raise_exception", |s: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, s))
        });
        let source = std::str::from_utf8(a.resource("text", "chat_template.jinja")?)?;
        // HF records the assistant token mask inside these blocks. Rendering an always-true
        // block preserves the body and both whitespace-control markers for inference.
        let template = source
            .replace("{%- generation %}", "{%- if true %}")
            .replace("{%- endgeneration %}", "{%- endif %}");
        env.add_template_owned("chat", template)?;
        Ok(Self {
            tokenizer,
            env,
            image_id,
        })
    }
    pub fn prepare(&self, req: &Value, max: usize, vision: bool, preserve: bool) -> Result<Prompt> {
        let options = crate::reasoning::Options::read(req, max)?;
        self.render(req, max, vision, preserve, options)
    }
    fn render(
        &self,
        req: &Value,
        max: usize,
        vision: bool,
        preserve: bool,
        options: crate::reasoning::Options,
    ) -> Result<Prompt> {
        let messages = req["messages"]
            .as_array()
            .context("messages must be an array")?;
        ensure!(!messages.is_empty(), "messages cannot be empty");
        let mut pictures = Vec::new();
        for message in messages {
            if let Some(parts) = message["content"].as_array() {
                for part in parts {
                    match part["type"].as_str() {
                        Some("image_url") => {
                            ensure!(vision, "vision is disabled");
                            let url = part["image_url"]["url"]
                                .as_str()
                                .or_else(|| part["image_url"].as_str())
                                .context("missing image URL")?;
                            pictures.push(Picture::decode(url)?);
                        }
                        Some("text") => {}
                        _ => bail!("unsupported content type {}", part["type"]),
                    }
                }
            }
        }
        let mut normalized = messages.clone();
        for msg in &mut normalized {
            if let Some(alias) = msg.get("reasoning").cloned() {
                if let Some(current) = msg.get("reasoning_content") {
                    ensure!(current == &alias, "conflicting assistant reasoning fields")
                } else {
                    msg["reasoning_content"] = alias;
                }
            }
            if let Some(calls) = msg.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls {
                    if let Some(raw) = call["function"]["arguments"].as_str() {
                        call["function"]["arguments"] = serde_json::from_str(raw)
                            .context("tool arguments must contain JSON")?;
                    }
                }
            }
        }
        let tools = match req.get("tool_choice").and_then(Value::as_str) {
            Some("none") => None,
            Some("auto") => req.get("tools"),
            None if req["tool_choice"].is_null() => req.get("tools"),
            _ => bail!("required or named tool choice is unsupported"),
        };
        let mut context = json!({"messages":normalized,"add_generation_prompt":true,"preserve_thinking":preserve,"tools":tools});
        if let Some(kwargs) = req.get("chat_template_kwargs") {
            for (k, v) in kwargs
                .as_object()
                .context("chat_template_kwargs must be an object")?
            {
                ensure!(
                    !matches!(
                        k.as_str(),
                        "messages" | "tools" | "add_generation_prompt" | "continue_final_message"
                    ),
                    "reserved template argument {k}"
                );
                if !v.is_null() {
                    context[k] = v.clone();
                }
            }
        }
        if let Some(value) = req.get("preserve_thinking").filter(|v| !v.is_null()) {
            if let Some(other) = req["chat_template_kwargs"]
                .get("preserve_thinking")
                .filter(|v| !v.is_null())
            {
                ensure!(value == other, "conflicting preserve_thinking");
            }
            context["preserve_thinking"] = value.clone();
        }
        let thinking = options.budget_for(options.max_new) > 0;
        context["enable_thinking"] = json!(thinking);
        // This artifact's template accepts low, medium or xhigh while thinking.
        // High and max use its deep prompt with separate runtime token limits.
        context["reasoning_effort"] = json!(match (thinking, options.effort) {
            (false, _) => "none",
            (true, "high") => "xhigh",
            (_, level) => level,
        });
        let text = self.env.get_template("chat")?.render(context)?;
        let encoded = self
            .tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::msg)?;
        let mut ids = Vec::new();
        let mut positions = Vec::new();
        let mut p = 0;
        let mut images = Vec::new();
        let mut pictures = pictures.into_iter();
        for &id in encoded.get_ids() {
            if id == self.image_id {
                let image = pictures.next().context("image placeholder has no image")?;
                let (h, w) = (image.height / 2, image.width / 2);
                ensure!(ids.len() + h * w <= max, "image exceeds context");
                images.push((ids.len(), image));
                for y in 0..h {
                    for x in 0..w {
                        ids.push(id);
                        positions.push([p, p + y as u32, p + x as u32]);
                    }
                }
                p += h.max(w) as u32;
            } else {
                ids.push(id);
                positions.push([p; 3]);
                p += 1;
            }
            ensure!(ids.len() <= max, "prompt exceeds context");
        }
        ensure!(
            pictures.next().is_none() && !ids.is_empty(),
            "invalid rendered prompt"
        );
        let limit = options.max_new.min(max - ids.len());
        let reasoning_budget = options.budget_for(limit);
        if thinking && reasoning_budget == 0 {
            return self.render(
                req,
                max,
                vision,
                preserve,
                crate::reasoning::Options {
                    budget: 0,
                    ..options
                },
            );
        }
        ensure!(options.max_new == 0 || limit > 0, "no space for completion");
        Ok(Prompt {
            ids,
            positions,
            images,
            next_position: p,
            reasoning_budget,
            limit,
        })
    }
}
