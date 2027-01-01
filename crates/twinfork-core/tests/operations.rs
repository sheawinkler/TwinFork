use serde_json::{json, Value};
use twinfork_core::{digest, openapi, runtime::*, Config};
fn exercise(data: Value) -> Run {
    let scenario = serde_json::from_value(data).unwrap();
    run(
        &Config::default(),
        &scenario,
        &State::default(),
        &Faults::default(),
    )
    .unwrap()
}
#[test]
fn payment_intent_requires_capture_and_caps_partial_refunds() {
    let r = exercise(json!({"steps":[
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/payment_intents","body":{"amount":420,"capture_method":"manual"}},
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/payment_intents/pi_00000001/confirm"},
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/payment_intents/pi_00000001/capture"},
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/payment_intents/pi_00000001/cancel","status":400},
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/refunds","body":{"amount":100,"payment_intent":"pi_00000001"}},
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/refunds","body":{"amount":321,"payment_intent":"pi_00000001"},"status":400},
        {"kind":"http","host":"api.stripe.com","method":"POST","path":"/v1/refunds","body":{"payment_intent":"pi_00000001"}},
        {"kind":"http","host":"api.stripe.com","path":"/v1/payment_intents/pi_00000001"}
    ]}));
    assert!(r.findings.is_empty(), "{:?}", r.findings);
    assert_eq!(r.events[1].output["body"]["status"], "requires_capture");
    assert_eq!(r.events[2].output["body"]["status"], "succeeded");
    assert_eq!(r.events[6].output["body"]["amount"], 320);
    assert_eq!(r.events[7].output["body"]["refunded"], true);
    assert_eq!(r.state.pending.len(), 5);
}
#[test]
fn issue_comments_are_distinct_from_issues_and_merge_is_terminal() {
    let r = exercise(json!({"steps":[
        {"kind":"http","host":"api.github.com","method":"POST","path":"/repos/u/r/issues","body":{"title":"Issue"}},
        {"kind":"http","host":"api.github.com","method":"POST","path":"/repos/u/r/issues/1/comments","body":{"body":"Detail"}},
        {"kind":"http","host":"api.github.com","path":"/repos/u/r/issues"},
        {"kind":"http","host":"api.github.com","method":"POST","path":"/repos/u/r/pulls","body":{"title":"Fix","head":"update","base":"main"}},
        {"kind":"http","host":"api.github.com","method":"PUT","path":"/repos/u/r/pulls/2/merge"},
        {"kind":"http","host":"api.github.com","method":"PUT","path":"/repos/u/r/pulls/2/merge","status":405}
    ]}));
    assert!(r.findings.is_empty(), "{:?}", r.findings);
    assert_eq!(r.events[2].output["body"].as_array().unwrap().len(), 1);
    assert_eq!(r.events[2].output["body"][0]["comments"], 1);
    assert_eq!(r.events[4].output["body"]["merged"], true);
}

fn embeddings(state: &mut State, cfg: &Config, body: Value) -> Value {
    let step = Step {
        kind: "http".into(),
        host: "api.openai.com".into(),
        method: "POST".into(),
        path: "/v1/embeddings".into(),
        body,
        ..Default::default()
    };
    request(state, &step, cfg, &Faults::default(), &Default::default()).unwrap()
}

#[test]
fn embeddings_follow_the_text_across_batches_and_replays() {
    let cfg = Config::default();
    let mut state = State::default();
    let body = json!({"model":"small", "input":"café", "dimensions":37});
    let first = embeddings(&mut state, &cfg, body.clone());
    assert_eq!(first["status"], 200);
    let vector = &first["body"]["data"][0]["embedding"];
    assert_eq!(vector.as_array().unwrap().len(), 37);
    let norm: f64 = vector
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_f64().unwrap().powi(2))
        .sum();
    assert!((norm - 1.0).abs() < 1e-5);
    state.tick += 1;
    let batch = embeddings(
        &mut state,
        &cfg,
        json!({
            "model":"small", "input":["tea","café","café"], "dimensions":37
        }),
    );
    let list = &batch["body"];
    assert_eq!(list["object"], "list");
    assert_eq!(list["model"], "small");
    assert_eq!(list["usage"], json!({"prompt_tokens":3, "total_tokens":3}));
    assert_eq!(list["data"].as_array().unwrap().len(), 3);
    for (index, row) in list["data"].as_array().unwrap().iter().enumerate() {
        assert_eq!(row["object"], "embedding");
        assert_eq!(row["index"], index);
        assert_eq!(&row["embedding"] == vector, index != 0);
    }
    assert_eq!(embeddings(&mut State::default(), &cfg, body.clone()), first);
    let other = Config {
        seed: cfg.seed + 1,
        ..cfg.clone()
    };
    assert_ne!(
        &embeddings(&mut state, &other, body)["body"]["data"][0]["embedding"],
        vector
    );
    let renamed = embeddings(
        &mut state,
        &cfg,
        json!({"model":"smallc","input":"afé","dimensions":37}),
    );
    assert_ne!(&renamed["body"]["data"][0]["embedding"], vector);
    assert!(state.pending.is_empty() && state.records.is_empty());
}

#[test]
fn default_embedding_sizes_keep_unit_length() {
    for (model, width) in [
        ("text-embedding-3-small", 1536),
        ("text-embedding-3-large", 3072),
    ] {
        let response = embeddings(
            &mut State::default(),
            &Config::default(),
            json!({"model":model, "input":"example"}),
        );
        let row = response["body"]["data"][0]["embedding"].as_array().unwrap();
        assert_eq!(row.len(), width);
        let norm = row
            .iter()
            .map(|v| v.as_f64().unwrap().powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6, "{model} norm: {norm}");
    }
}

#[test]
fn sdk_base64_decodes_to_the_float_embedding() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let mut state = State::default();
    let cfg = Config::default();
    let mut body = json!({"model":"text-embedding-3-small","input":"example"});
    let floats = embeddings(&mut state, &cfg, body.clone());
    let row = &floats["body"]["data"][0]["embedding"];
    assert_eq!(row.as_array().unwrap().len(), 1536);
    body["encoding_format"] = json!("base64");
    let encoded = embeddings(&mut state, &cfg, body);
    let bytes = STANDARD
        .decode(encoded["body"]["data"][0]["embedding"].as_str().unwrap())
        .unwrap();
    let expected: Vec<u8> = row
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|n| (n.as_f64().unwrap() as f32).to_le_bytes())
        .collect();
    assert_eq!(bytes, expected);
}

#[test]
fn invalid_embedding_batches_fail_as_one_and_the_next_request_works() {
    let mut state = State::default();
    let cfg = Config::default();
    for input in [
        json!(""),
        json!([]),
        json!(["a", ""]),
        json!(["a", 2]),
        json!(vec!["ok"; 2049]),
        json!(null),
    ] {
        let bad = embeddings(&mut state, &cfg, json!({"model":"m","input":input}));
        assert_eq!(bad["status"], 400);
        assert!(bad["body"].get("data").is_none());
    }
    for body in [
        json!({"input":"ok"}),
        json!({"model":"m"}),
        json!({"model":"m","input":"ok","encoding_format":"hex"}),
    ] {
        let bad = embeddings(&mut state, &cfg, body);
        assert_eq!(bad["status"], 400);
        assert_eq!(bad["body"]["error"]["type"], "invalid_request_error");
    }
    for dimensions in [json!(0), json!(-1), json!(1.5), json!("4"), json!(u64::MAX)] {
        let bad = embeddings(
            &mut state,
            &cfg,
            json!({"model":"m","input":"ok","dimensions":dimensions}),
        );
        assert_eq!(bad["status"], 400);
    }
    let bad = embeddings(
        &mut state,
        &cfg,
        json!({"model":"m","input":vec!["ok"; 100], "dimensions":3072}),
    );
    assert_eq!(bad["status"], 400);
    let good = embeddings(
        &mut state,
        &cfg,
        json!({"model":"text-embedding-3-large","input":"ok"}),
    );
    assert_eq!(good["status"], 200);
    assert_eq!(
        good["body"]["data"][0]["embedding"]
            .as_array()
            .unwrap()
            .len(),
        3072
    );
}

#[test]
fn every_provider_retries_once_and_enforces_its_own_budget() {
    use hmac::{Hmac, Mac};
    use sha2::Sha256;
    let mut state = State::default();
    let hash = digest("small:hi");
    let cfg = Config {
        rate_limit: 1,
        ..Default::default()
    };
    for (host, verb, path, body) in [
        (
            "api.stripe.com",
            "POST",
            "/v1/charges",
            json!({"amount":33}),
        ),
        (
            "api.github.com",
            "POST",
            "/repos/u/r/issues",
            json!({"title":"Test"}),
        ),
        (
            "slack.com",
            "POST",
            "/api/chat.postMessage",
            json!({"channel":"dev","text":"QA"}),
        ),
        (
            "auth0.local",
            "POST",
            "/api/v2/users",
            json!({"email":"masked@example.test"}),
        ),
        (
            "s3.amazonaws.com",
            "PUT",
            "/bucket/file",
            json!({"size":17}),
        ),
        (
            "api.openai.com",
            "POST",
            "/v1/responses",
            json!({"model":"small","input":"hi"}),
        ),
        (
            "api.anthropic.com",
            "POST",
            "/v1/messages",
            json!({"model":"small","messages":[{"content":[{"type":"text","text":"hi"}]}]}),
        ),
    ] {
        if host.contains("openai") || host.contains("anthropic") {
            state.records.insert(
                format!("{host}/responses/{hash}"),
                json!({"text":"fixture reply"}),
            );
        }
        let mut s = Step {
            kind: "http".into(),
            method: verb.into(),
            host: host.into(),
            path: path.into(),
            body,
            key: "retry".into(),
            ..Default::default()
        };
        let send = |st: &mut State, step: &Step| {
            request(st, step, &cfg, &Faults::default(), &Default::default()).unwrap()
        };
        let pending = state.pending.len();
        let first = send(&mut state, &s);
        assert!(
            first["status"].as_u64().is_some_and(|v| v < 300),
            "{host}: {first}"
        );
        assert_eq!(send(&mut state, &s), first);
        assert_eq!(state.pending.len(), pending + 1);
        let event = state.pending.last().unwrap();
        assert_eq!(event["payload"]["source"], host);
        assert!(!event.to_string().contains("masked@example"));
        let mut mac = Hmac::<Sha256>::new_from_slice(b"fixture-42").unwrap();
        mac.update(event["payload"].to_string().as_bytes());
        assert_eq!(
            event["signature"],
            format!("{:x}", mac.finalize().into_bytes())
        );
        s.body = json!({"changed":true});
        assert_eq!(send(&mut state, &s)["status"], 409);
        s.key = "next".into();
        assert_eq!(send(&mut state, &s)["status"], 429);
    }
}
#[test]
fn nested_yaml_constraints_and_reusable_examples_are_applied() {
    let yaml = br##"
openapi: 3.0.3
paths:
  /orders/{id}:
    parameters:
      - {name: id, in: path, required: true, schema: {type: integer, minimum: 1}}
    put:
      requestBody:
        required: true
        content:
          application/json:
            schema:
              type: object
              required: [lines]
              properties:
                lines:
                  type: array
                  minItems: 1
                  items: {$ref: '#/components/schemas/Line'}
      responses:
        "201": {description: inserted}
    get:
      responses:
        "200":
          content:
            application/json:
              example: {state: queued}
components:
  schemas:
    Line:
      type: object
      required: [units]
      properties:
        units: {type: integer, minimum: 1}
"##;
    let doc = openapi::document(yaml).unwrap();
    let routes = openapi::generate(&doc).unwrap();
    let r = exercise(json!({"routes":routes,"steps":[
        {"kind":"http","host":"sample.test","path":"/orders/0","status":422},
        {"kind":"http","host":"sample.test","path":"/orders/1"},
        {"kind":"http","host":"sample.test","method":"PUT","path":"/orders/1","body":{"lines":[{"units":0}]},"status":422},
        {"kind":"http","host":"sample.test","method":"PUT","path":"/orders/1","body":{"lines":[{"units":2}]},"status":201},
        {"kind":"http","host":"sample.test","path":"/orders/1"}
    ]}));
    assert!(r.findings.is_empty(), "{:?}", r.findings);
    assert_eq!(r.events[1].output["body"]["state"], "queued");
    assert_eq!(r.events[4].output["body"]["lines"][0]["units"], 2);
    let mut bad = doc;
    bad["components"]["schemas"]["Line"] = json!({"$ref":"https://external.invalid/schema"});
    assert!(openapi::generate(&bad).is_err());
}
#[test]
fn seed_rejects_a_dangling_cross_provider_reference_atomically() {
    let mut data = json!({"steps":[
        {"kind":"migration","sql":"CREATE TABLE owners(id INTEGER PRIMARY KEY, ext TEXT); CREATE TABLE orders(id INTEGER, owner INTEGER REFERENCES owners(id)); INSERT INTO owners VALUES(1,'cus_abc'),(2,'cus_xyz'); INSERT INTO orders VALUES(1,1),(2,2);"},
        {"kind":"seed","host":"api.stripe.com","path":"/v1/customers/{id}","sql":"SELECT ext FROM owners WHERE id=1","key":"ext"},
        {"kind":"seed","host":"s3.amazonaws.com","path":"/receipts/{id}","key":"id","body":{"references":{"customer":"api.stripe.com/v1/customers/{id}"}},"sql":"SELECT o.id, u.ext AS customer FROM orders o JOIN owners u ON u.id=o.owner ORDER BY o.id"}
    ]});
    let r = exercise(data.clone());
    assert_eq!(r.findings.len(), 1);
    assert!(!r.state.records.contains_key("s3.amazonaws.com/receipts/1"));
    data["steps"][1]["sql"] = json!("SELECT ext FROM owners");
    let r = exercise(data);
    assert!(r.findings.is_empty(), "{:?}", r.findings);
    assert_eq!(
        r.state.records["s3.amazonaws.com/receipts/2"]["customer"],
        "cus_xyz"
    );
}
