//! Runs the real binary for the parts that need no model.

use std::process::{Command, Output};

fn whispry(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_whispry"))
        .args(args)
        .env("WHISPRY_PYTHON", "")
        .output()
        .unwrap()
}

fn whispry_with_models(dir: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_whispry"))
        .args(args)
        .env("WHISPRY_PYTHON", "")
        .env("WHISPRY_MODEL_DIR", dir)
        .output()
        .unwrap()
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

fn fake_model(dir: &std::path::Path, folder: &str) {
    let target = dir.join(folder);
    std::fs::create_dir_all(&target).unwrap();
    for file in ["config.json", "model.bin", "tokenizer.json"] {
        std::fs::write(target.join(file), "x").unwrap();
    }
}

#[test]
fn prints_its_version() {
    let output = whispry(&["--version"]);
    assert!(output.status.success());
    assert!(text(&output.stdout).starts_with("whispry 0."));
}

#[test]
fn devices_lists_the_cpu_and_the_gpu() {
    let output = whispry(&["devices"]);
    let out = text(&output.stdout);
    assert!(output.status.success());
    assert!(out.contains("CPU threads:"), "{out}");
    assert!(out.contains("CPU: int8"), "{out}");
    assert!(out.contains("NVIDIA GPU (CUDA)"), "{out}");
    assert!(out.contains("FFmpeg:"), "{out}");
}

#[test]
fn a_missing_file_is_a_usage_error() {
    let output = whispry(&["transcribe", "/nonexistent/missing.wav"]);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("File not found"));
}

#[test]
fn unknown_models_and_languages_are_rejected() {
    for args in [
        ["transcribe", "a.wav", "--model", "huge"],
        ["transcribe", "a.wav", "--model", "a/b/c"],
        ["transcribe", "a.wav", "--language", "xx"],
        ["transcribe", "a.wav", "--device", "tpu"],
    ] {
        assert_eq!(whispry(&args).status.code(), Some(2), "{args:?}");
    }
}

#[test]
fn an_out_of_range_chunk_length_is_a_usage_error() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("a.wav");
    std::fs::write(&audio, b"").unwrap();
    let output = whispry(&[
        "transcribe",
        audio.to_str().unwrap(),
        "--chunk-minutes",
        "99",
    ]);
    assert_eq!(output.status.code(), Some(2));
    assert!(text(&output.stderr).contains("Chunk length"));
}

#[test]
fn models_lists_built_ins_and_downloaded_custom_models_with_tags() {
    let dir = tempfile::tempdir().unwrap();
    fake_model(dir.path(), "small");
    let tagged = whispry_with_models(
        dir.path(),
        &["tag", "me/whisper-persian", "Persian,", "fast"],
    );
    assert!(tagged.status.success(), "{}", text(&tagged.stderr));
    assert!(text(&tagged.stdout).contains("Persian, fast"));

    // A tagged model that is not downloaded yet is not listed as downloaded.
    let out = text(&whispry_with_models(dir.path(), &["models"]).stdout);
    assert!(out.contains("small"), "{out}");
    assert!(out.contains("downloaded"), "{out}");
    assert!(!out.contains("me/whisper-persian"), "{out}");

    fake_model(dir.path(), "me--whisper-persian");
    fake_model(dir.path(), "other--incomplete");
    std::fs::remove_file(dir.path().join("other--incomplete/model.bin")).unwrap();
    let out = text(&whispry_with_models(dir.path(), &["models"]).stdout);
    assert!(out.contains("me/whisper-persian [Persian, fast]"), "{out}");
    assert!(!out.contains("other/incomplete"), "{out}");

    let cleared = whispry_with_models(dir.path(), &["tag", "me/whisper-persian"]);
    assert!(cleared.status.success(), "{}", text(&cleared.stderr));
    assert!(text(&cleared.stdout).contains("Cleared tags"));
    let out = text(&whispry_with_models(dir.path(), &["models"]).stdout);
    assert!(out.contains("me/whisper-persian"), "{out}");
    assert!(!out.contains("[Persian"), "{out}");
}

#[test]
fn tags_are_only_accepted_for_custom_repositories() {
    let dir = tempfile::tempdir().unwrap();
    for model in ["small", "not-a-model"] {
        let output = whispry_with_models(dir.path(), &["tag", model, "Persian"]);
        assert_eq!(output.status.code(), Some(2), "{model}");
    }
}

#[test]
fn an_unavailable_gpu_is_a_clean_error() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("a.wav");
    std::fs::write(&audio, b"").unwrap();
    // Only meaningful on machines without a usable GPU, like CI runners.
    if text(&whispry(&["devices"]).stdout).contains("[available]   NVIDIA") {
        return;
    }
    let output = whispry(&["transcribe", audio.to_str().unwrap(), "--device", "cuda"]);
    assert_eq!(output.status.code(), Some(1));
    // macOS says CUDA is not supported there; other systems say no GPU was found.
    assert!(
        text(&output.stderr).contains("No NVIDIA GPU")
            || text(&output.stderr).contains("not supported on macOS"),
        "{}",
        text(&output.stderr)
    );
}
