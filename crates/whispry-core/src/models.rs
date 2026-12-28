//! Locate cached Whisper models or download them.
//!
//! Models are stored as plain files in `<cache>/<model name>/`, the same
//! layout earlier versions used, so models downloaded before are found.
//!
//! A repository that is already CTranslate2 (faster-whisper) is downloaded
//! as is. A plain Transformers Whisper checkpoint is converted once with
//! CTranslate2's own Python converter, when the user has it installed.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use crate::cancel::CancelToken;
use crate::config::{model_folder, model_repository};
use crate::events::{Event, EventSink, Stage};
use crate::platform::Os;
use crate::process::command;

/// Files fetched from the model repository. `.*` matches any extension.
pub const MODEL_FILES: &[&str] = &[
    "config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
    "preprocessor_config.json",
];

/// Without these the engine cannot load the model: `config.json` and
/// `model.bin` for CTranslate2 and `tokenizer.json` for the Whisper wrapper.
/// (The vocabulary file is fetched too. `preprocessor_config.json` is fetched
/// when the repository has it; the faster-whisper conversions do not, so it is
/// written locally when missing, see [`ensure_preprocessor_config`].)
pub const REQUIRED_FILES: &[&str] = &["config.json", "model.bin", "tokenizer.json"];

const PREPROCESSOR_CONFIG: &str = "preprocessor_config.json";

/// The audio settings Whisper models share: 16 kHz audio in 30 second windows.
/// Only the mel band count differs (see [`mel_bins`]). The engine computes the
/// mel filters itself.
const DEFAULT_PREPROCESSOR_CONFIG: &str = r#"{
  "chunk_length": 30,
  "feature_extractor_type": "WhisperFeatureExtractor",
  "feature_size": __MELS__,
  "hop_length": 160,
  "n_fft": 400,
  "n_samples": 480000,
  "nb_max_frames": 3000,
  "padding_side": "right",
  "padding_value": 0.0,
  "processor_class": "WhisperProcessor",
  "return_attention_mask": false,
  "sampling_rate": 16000
}
"#;

/// Mel bands: large-v3 and its derivatives (turbo, distil) use 128, the rest 80.
fn mel_bins(model: &str) -> u32 {
    if model.contains("large-v3") || model.contains("turbo") {
        128
    } else {
        80
    }
}

/// Make sure the model folder has the audio settings file the engine reads,
/// writing the standard Whisper settings when the download did not include it.
pub fn ensure_preprocessor_config(model_dir: &Path, model: &str) -> std::io::Result<()> {
    write_preprocessor_config(model_dir, mel_bins(model))
}

fn write_preprocessor_config(model_dir: &Path, mels: u32) -> std::io::Result<()> {
    let path = model_dir.join(PREPROCESSOR_CONFIG);
    if path.is_file() {
        return Ok(());
    }
    std::fs::write(
        path,
        DEFAULT_PREPROCESSOR_CONFIG.replace("__MELS__", &mels.to_string()),
    )
}

const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

/// Progress is reported at most once per this many bytes.
const PROGRESS_STEP: u64 = 1 << 20;

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("Unknown model: {0}")]
    Unknown(String),
    #[error("Could not download the model: {0}")]
    Network(String),
    #[error("Could not save the model: {0}")]
    Io(#[from] std::io::Error),
    #[error(
        "The model repository is missing {0}; Whispry needs a CTranslate2 (faster-whisper) model, \
         or a Whisper model it can convert"
    )]
    Incomplete(String),
    #[error("This is not a Whisper model ({0}); Whispry can only run Whisper models")]
    NotWhisper(String),
    #[error(
        "{0} has to be converted to CTranslate2 first, and that needs Python 3 with the converter. \
         Install it with: pip install \"ctranslate2<=4.8.5\" transformers torch   \
         (4.8.5 is the CTranslate2 version built into Whispry). \
         Or use a model that is already CTranslate2 (faster-whisper)."
    )]
    ConverterMissing(String),
    #[error("Converting the model to CTranslate2 failed:\n{0}")]
    Conversion(String),
    #[error("Download cancelled")]
    Cancelled,
}

/// Where models are cached for this user, following each OS's convention.
///
/// `WHISPRY_MODEL_DIR` overrides it.
pub fn default_model_directory() -> PathBuf {
    model_directory_for(
        Os::current(),
        |name| std::env::var_os(name),
        std::env::home_dir(),
    )
}

fn model_directory_for(
    os: Os,
    env: impl Fn(&str) -> Option<OsString>,
    home: Option<PathBuf>,
) -> PathBuf {
    if let Some(path) = env("WHISPRY_MODEL_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(path);
    }

    let home = home.unwrap_or_else(|| PathBuf::from("."));
    let base = match os {
        Os::Windows => env("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join("AppData").join("Local")),
        Os::MacOs => home.join("Library").join("Caches"),
        Os::Linux | Os::Other => env("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".cache")),
    };
    base.join("whispry").join("models")
}

/// A `models` folder beside the executable, for portable installs.
fn bundled_model_directory() -> Option<PathBuf> {
    Some(std::env::current_exe().ok()?.parent()?.join("models"))
}

pub fn is_model_cached(model: &str, directory: &Path) -> bool {
    let destination = directory.join(model_folder(model));
    REQUIRED_FILES
        .iter()
        .all(|name| destination.join(name).is_file())
}

fn model_directories(directory: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = vec![directory.map_or_else(default_model_directory, Path::to_path_buf)];
    if directory.is_none() {
        candidates.extend(bundled_model_directory());
    }
    candidates
}

/// The directory of an already-downloaded model, if any.
pub fn find_cached_model(model: &str, directory: Option<&Path>) -> Option<PathBuf> {
    model_directories(directory)
        .into_iter()
        .find(|candidate| is_model_cached(model, candidate))
        .map(|candidate| candidate.join(model_folder(model)))
}

/// The Hugging Face repository stored in a custom model folder, if it is one.
fn model_from_folder(folder: &str) -> Option<String> {
    let (owner, repo) = folder.split_once("--")?;
    let model = format!("{owner}/{repo}");
    model_repository(&model)?;
    Some(model)
}

/// File inside a model folder where the user's own tags are stored.
const MODEL_TAGS_FILE: &str = ".whispry-tags";

/// Parse comma- or newline-separated model tags, dropping blanks and duplicates.
pub fn parse_model_tags(text: &str) -> Vec<String> {
    let mut tags = Vec::new();
    for tag in text.split([',', '\n', '\r']) {
        let tag = tag.trim();
        if !tag.is_empty() && !tags.iter().any(|existing| existing == tag) {
            tags.push(tag.to_string());
        }
    }
    tags
}

/// The tags saved for a model folder, if any.
pub fn read_model_tags(model_dir: &Path) -> Vec<String> {
    std::fs::read_to_string(model_dir.join(MODEL_TAGS_FILE))
        .map(|text| parse_model_tags(&text))
        .unwrap_or_default()
}

/// Save the user's tags for a model folder. No file is kept when there are none.
pub fn write_model_tags(model_dir: &Path, tags: &[String]) -> std::io::Result<()> {
    let path = model_dir.join(MODEL_TAGS_FILE);
    if tags.is_empty() {
        return match std::fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        };
    }
    let mut text = tags.join("\n");
    text.push('\n');
    std::fs::write(path, text)
}

fn model_destination(model: &str, directory: Option<&Path>) -> PathBuf {
    directory
        .map_or_else(default_model_directory, Path::to_path_buf)
        .join(model_folder(model))
}

fn model_tags_directory(model: &str, directory: Option<&Path>) -> Option<PathBuf> {
    model_repository(model)?;
    Some(find_cached_model(model, directory).unwrap_or_else(|| model_destination(model, directory)))
}

/// The tags saved for a model, whether or not it has been downloaded yet.
pub fn load_model_tags(model: &str, directory: Option<&Path>) -> Vec<String> {
    model_tags_directory(model, directory)
        .map(|target| read_model_tags(&target))
        .unwrap_or_default()
}

/// Save tags for a model, even before it has been downloaded.
///
/// For a cached model the tags go in its cache folder. For a custom repository
/// that is not downloaded yet, its future folder is created so the tags remain
/// once the download finishes.
pub fn save_model_tags(
    model: &str,
    directory: Option<&Path>,
    tags: &[String],
) -> std::io::Result<()> {
    let target = model_tags_directory(model, directory).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("Unknown model: {model}"),
        )
    })?;
    if !tags.is_empty() {
        std::fs::create_dir_all(&target)?;
    }
    write_model_tags(&target, tags)
}

/// Complete custom models already in the cache, as `owner/repo` names, sorted.
pub fn downloaded_custom_models(directory: Option<&Path>) -> Vec<String> {
    let mut models = BTreeSet::new();
    for root in model_directories(directory) {
        let Ok(entries) = std::fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(folder) = entry.file_name().to_str().map(str::to_string) else {
                continue;
            };
            let Some(model) = model_from_folder(&folder) else {
                continue;
            };
            if is_model_cached(&model, &root) {
                models.insert(model);
            }
        }
    }
    models.into_iter().collect()
}

fn wanted(name: &str) -> bool {
    MODEL_FILES
        .iter()
        .any(|pattern| match pattern.strip_suffix(".*") {
            Some(stem) => name
                .strip_prefix(stem)
                .is_some_and(|rest| rest.starts_with('.') && rest.len() > 1),
            None => *pattern == name,
        })
}

struct RemoteFile {
    name: String,
    size: Option<u64>,
}

fn http_agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build()
        .into()
}

fn network_error(error: impl std::fmt::Display) -> ModelError {
    ModelError::Network(error.to_string())
}

/// What a Hugging Face repository holds.
enum Remote {
    /// Already CTranslate2: the files to download.
    Ready(Vec<RemoteFile>),
    /// A Transformers checkpoint, to convert. The flags say whether the
    /// repository has a `tokenizer.json` and its own audio settings file.
    Transformers { tokenizer: bool, preprocessor: bool },
}

/// Weight files that mark a Transformers checkpoint.
const TRANSFORMERS_WEIGHTS: &[&str] = &[
    "model.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
];

fn list_files(agent: &ureq::Agent, endpoint: &str, repository: &str) -> Result<Remote, ModelError> {
    let url = format!("{endpoint}/api/models/{repository}?blobs=true");
    let text = agent
        .get(&url)
        .call()
        .map_err(|error| match error {
            ureq::Error::StatusCode(404) => {
                ModelError::Network(format!("{repository} was not found on Hugging Face"))
            }
            error => network_error(error),
        })?
        .body_mut()
        .read_to_string()
        .map_err(network_error)?;
    let listing: serde_json::Value = serde_json::from_str(&text).map_err(network_error)?;

    let all: Vec<RemoteFile> = listing["siblings"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            Some(RemoteFile {
                name: entry["rfilename"].as_str()?.to_string(),
                size: entry["size"].as_u64(),
            })
        })
        .collect();
    let has = |name: &str| all.iter().any(|file| file.name == name);

    if let Some(missing) = REQUIRED_FILES.iter().find(|required| !has(required)) {
        if has("config.json") && TRANSFORMERS_WEIGHTS.iter().any(|weights| has(weights)) {
            return Ok(Remote::Transformers {
                tokenizer: has("tokenizer.json"),
                preprocessor: has(PREPROCESSOR_CONFIG),
            });
        }
        return Err(ModelError::Incomplete((*missing).to_string()));
    }

    let mut files: Vec<RemoteFile> = all.into_iter().filter(|file| wanted(&file.name)).collect();
    // The big file goes last, so a model that has all required files is whole.
    files.sort_by_key(|file| file.name == "model.bin");
    Ok(Remote::Ready(files))
}

fn fetch_text(agent: &ureq::Agent, url: &str) -> Result<String, ModelError> {
    agent
        .get(url)
        .call()
        .map_err(network_error)?
        .body_mut()
        .read_to_string()
        .map_err(network_error)
}

/// Whether `config.json` (from the Transformers repository) describes a
/// Whisper model, and if so how many mel bands it expects.
fn whisper_mel_bins(repository: &str, config: &str) -> Result<u32, ModelError> {
    let config: serde_json::Value = serde_json::from_str(config).unwrap_or_default();
    let kind = config["model_type"].as_str().unwrap_or("unknown");
    let whisper = kind == "whisper"
        || config["architectures"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|name| name.as_str())
            .any(|name| name.starts_with("Whisper"));
    if !whisper {
        return Err(ModelError::NotWhisper(kind.to_string()));
    }
    Ok(config["num_mel_bins"]
        .as_u64()
        .map_or_else(|| mel_bins(repository), |bins| bins as u32))
}

struct Download<'a> {
    on_event: EventSink<'a>,
    cancel: &'a CancelToken,
    total: Option<f64>,
    completed: u64,
    reported: u64,
}

impl Download<'_> {
    fn report(&mut self, force: bool) {
        if force || self.completed - self.reported >= PROGRESS_STEP {
            self.reported = self.completed;
            (self.on_event)(Event::Progress {
                stage: Stage::Model,
                completed: self.completed as f64,
                total: self.total,
                unit: "B".into(),
            });
        }
    }

    fn fetch(
        &mut self,
        agent: &ureq::Agent,
        url: &str,
        destination: &Path,
    ) -> Result<(), ModelError> {
        let mut response = agent.get(url).call().map_err(network_error)?;
        let partial = destination.with_extension("part");
        let result = self.copy(&mut response.body_mut().as_reader(), &partial);
        match result {
            Ok(()) => Ok(std::fs::rename(&partial, destination)?),
            Err(error) => {
                let _ = std::fs::remove_file(&partial);
                Err(error)
            }
        }
    }

    fn copy(&mut self, source: &mut dyn Read, partial: &Path) -> Result<(), ModelError> {
        let mut file = File::create(partial)?;
        let mut buffer = vec![0u8; 256 * 1024];
        loop {
            if self.cancel.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let count = source.read(&mut buffer).map_err(network_error)?;
            if count == 0 {
                return Ok(file.flush()?);
            }
            file.write_all(&buffer[..count])?;
            self.completed += count as u64;
            self.report(false);
        }
    }
}

/// How to start the CTranslate2 converter, tried in order: the script pip
/// installs, then the same module run through Python.
pub const CONVERTERS: &[(&str, &[&str])] = &[
    ("ct2-transformers-converter", &[]),
    ("python3", &["-m", "ctranslate2.converters.transformers"]),
    ("python", &["-m", "ctranslate2.converters.transformers"]),
    ("py", &["-m", "ctranslate2.converters.transformers"]),
];

type Converters<'a> = &'a [(&'a str, &'a [&'a str])];

fn download_model(
    agent: &ureq::Agent,
    endpoint: &str,
    repository: &str,
    destination: &Path,
    converters: Converters,
    on_event: EventSink,
    cancel: &CancelToken,
) -> Result<(), ModelError> {
    let files = match list_files(agent, endpoint, repository)? {
        Remote::Ready(files) => files,
        Remote::Transformers {
            tokenizer,
            preprocessor,
        } => {
            // Check what it is before the converter downloads gigabytes.
            let url = format!("{endpoint}/{repository}/resolve/main/config.json");
            let mels = whisper_mel_bins(repository, &fetch_text(agent, &url)?)?;
            if !tokenizer {
                return Err(ModelError::Incomplete("tokenizer.json".into()));
            }
            let copy: &[&str] = if preprocessor {
                &["tokenizer.json", PREPROCESSOR_CONFIG]
            } else {
                &["tokenizer.json"]
            };
            return convert_model(
                repository,
                destination,
                copy,
                mels,
                converters,
                on_event,
                cancel,
            );
        }
    };
    std::fs::create_dir_all(destination)?;

    let sizes: Option<Vec<u64>> = files.iter().map(|file| file.size).collect();
    let mut download = Download {
        on_event,
        cancel,
        total: sizes.map(|sizes| sizes.iter().sum::<u64>() as f64),
        completed: 0,
        reported: 0,
    };
    download.report(true);

    for file in &files {
        let url = format!("{endpoint}/{repository}/resolve/main/{}", file.name);
        download.fetch(agent, &url, &destination.join(&file.name))?;
    }
    download.report(true);
    Ok(())
}

/// Convert a Transformers Whisper repository into `destination`.
///
/// The converter downloads the original model itself. It writes to a sibling
/// folder that is renamed on success, so a failed or cancelled conversion
/// never leaves something that looks like a finished model.
fn convert_model(
    repository: &str,
    destination: &Path,
    copy: &[&str],
    mels: u32,
    converters: Converters,
    on_event: EventSink,
    cancel: &CancelToken,
) -> Result<(), ModelError> {
    let mut output = destination.as_os_str().to_owned();
    output.push(".converting");
    let output = PathBuf::from(output);
    let _ = std::fs::remove_dir_all(&output);
    let tags = std::fs::read(destination.join(MODEL_TAGS_FILE)).ok();

    on_event(Event::Log(format!(
        "{repository} is not CTranslate2 yet. Converting it now: this downloads the original \
         model and can take several minutes, but happens only once."
    )));
    let result = run_converters(repository, &output, copy, converters, cancel).and_then(|()| {
        write_preprocessor_config(&output, mels)?;
        if let Some(tags) = tags {
            std::fs::write(output.join(MODEL_TAGS_FILE), tags)?;
        }
        let _ = std::fs::remove_dir_all(destination);
        Ok(std::fs::rename(&output, destination)?)
    });
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&output);
    }
    result
}

fn run_converters(
    repository: &str,
    output: &Path,
    copy: &[&str],
    converters: Converters,
    cancel: &CancelToken,
) -> Result<(), ModelError> {
    for (program, prefix) in converters {
        if run_converter(program, prefix, repository, output, copy, cancel)? {
            return if output.join("model.bin").is_file() {
                Ok(())
            } else {
                Err(ModelError::Conversion(
                    "the converter finished without writing model.bin".into(),
                ))
            };
        }
    }
    Err(ModelError::ConverterMissing(repository.into()))
}

/// Run one converter. `Ok(false)` means it is not installed (the program is
/// missing, or Python or a module it needs is); `Ok(true)` means it finished.
fn run_converter(
    program: &str,
    prefix: &[&str],
    repository: &str,
    output: &Path,
    copy: &[&str],
    cancel: &CancelToken,
) -> Result<bool, ModelError> {
    // The child's output goes to a file: an unread pipe would fill up and
    // stall it, and inheriting the terminal would garble the TUI.
    let mut log = tempfile::tempfile()?;
    let mut converter = command(program);
    converter
        .args(prefix)
        .args(["--model", repository, "--output_dir"])
        .arg(output)
        .args(["--quantization", "float16", "--copy_files"])
        .args(copy)
        .arg("--force")
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log.try_clone()?);

    let mut child = match converter.spawn() {
        Ok(child) => child,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(ModelError::Conversion(error.to_string())),
    };
    let status = loop {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(ModelError::Cancelled);
        }
        if let Some(status) = child.try_wait()? {
            break status;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    if status.success() {
        return Ok(true);
    }

    let mut text = Vec::new();
    log.seek(SeekFrom::Start(0))?;
    log.read_to_end(&mut text)?;
    let text = String::from_utf8_lossy(&text);
    // The second is the Windows Store stub that stands in for a missing Python.
    if text.contains("No module named") || text.contains("Python was not found") {
        return Ok(false);
    }
    let lines: Vec<&str> = text
        .split(['\r', '\n'])
        .filter(|line| !line.trim().is_empty())
        .collect();
    Err(ModelError::Conversion(
        lines[lines.len().saturating_sub(5)..].join("\n"),
    ))
}

/// The local model directory, downloading the model if it is missing.
pub fn ensure_model(
    model: &str,
    on_event: EventSink,
    cancel: &CancelToken,
    directory: Option<&Path>,
) -> Result<PathBuf, ModelError> {
    let endpoint = std::env::var("HF_ENDPOINT").unwrap_or_else(|_| DEFAULT_ENDPOINT.to_string());
    ensure_model_from(
        &endpoint,
        &http_agent(),
        model,
        on_event,
        cancel,
        directory,
        CONVERTERS,
    )
}

fn ensure_model_from(
    endpoint: &str,
    agent: &ureq::Agent,
    model: &str,
    on_event: EventSink,
    cancel: &CancelToken,
    directory: Option<&Path>,
    converters: Converters,
) -> Result<PathBuf, ModelError> {
    let repository = model_repository(model).ok_or_else(|| ModelError::Unknown(model.into()))?;

    if let Some(cached) = find_cached_model(model, directory) {
        on_event(Event::Log(format!(
            "Using cached model: {}",
            cached.display()
        )));
        ensure_preprocessor_config(&cached, model)?;
        return Ok(cached);
    }

    let destination = model_destination(model, directory);
    on_event(Event::Log(format!(
        "Downloading model {model} to {}",
        destination.display()
    )));
    download_model(
        agent,
        endpoint.trim_end_matches('/'),
        repository,
        &destination,
        converters,
        on_event,
        cancel,
    )?;
    ensure_preprocessor_config(&destination, model)?;
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    fn fake_model(directory: &Path, name: &str) {
        let target = directory.join(name);
        std::fs::create_dir_all(&target).unwrap();
        for file in REQUIRED_FILES {
            std::fs::write(target.join(file), "x").unwrap();
        }
    }

    #[test]
    fn large_v3_models_get_128_mel_bands() {
        for model in ["large-v3", "large-v3-turbo", "me/distil-large-v3"] {
            let dir = tempfile::tempdir().unwrap();
            ensure_preprocessor_config(dir.path(), model).unwrap();
            let written = std::fs::read_to_string(dir.path().join(PREPROCESSOR_CONFIG)).unwrap();
            let settings: serde_json::Value = serde_json::from_str(&written).unwrap();
            assert_eq!(settings["feature_size"], 128, "{model}");
        }
    }

    #[test]
    fn missing_audio_settings_are_written_and_existing_ones_kept() {
        let dir = tempfile::tempdir().unwrap();
        ensure_preprocessor_config(dir.path(), "small").unwrap();
        let written = std::fs::read_to_string(dir.path().join(PREPROCESSOR_CONFIG)).unwrap();
        let settings: serde_json::Value = serde_json::from_str(&written).unwrap();
        assert_eq!(settings["sampling_rate"], 16000);
        assert_eq!(settings["feature_size"], 80);
        assert_eq!(settings["n_samples"], 480_000);

        std::fs::write(dir.path().join(PREPROCESSOR_CONFIG), "{}").unwrap();
        ensure_preprocessor_config(dir.path(), "small").unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join(PREPROCESSOR_CONFIG)).unwrap(),
            "{}"
        );
    }

    #[test]
    fn the_environment_variable_overrides_the_cache_folder() {
        let env = |name: &str| (name == "WHISPRY_MODEL_DIR").then(|| OsString::from("/models"));
        assert_eq!(
            model_directory_for(Os::Linux, env, None),
            PathBuf::from("/models")
        );
    }

    #[test]
    fn cache_folders_follow_each_os() {
        let home = Some(PathBuf::from("/home/me"));
        let none = |_: &str| None;
        assert_eq!(
            model_directory_for(Os::Linux, none, home.clone()),
            PathBuf::from("/home/me/.cache/whispry/models")
        );
        assert_eq!(
            model_directory_for(Os::MacOs, none, home.clone()),
            PathBuf::from("/home/me/Library/Caches/whispry/models")
        );
        let windows = |name: &str| (name == "LOCALAPPDATA").then(|| OsString::from("C:\\Local"));
        assert_eq!(
            model_directory_for(Os::Windows, windows, home),
            PathBuf::from("C:\\Local").join("whispry").join("models")
        );
        let xdg = |name: &str| (name == "XDG_CACHE_HOME").then(|| OsString::from("/xdg"));
        assert_eq!(
            model_directory_for(Os::Linux, xdg, None),
            PathBuf::from("/xdg/whispry/models")
        );
    }

    #[test]
    fn finds_a_cached_model() {
        let dir = tempfile::tempdir().unwrap();
        fake_model(dir.path(), "small");
        assert_eq!(
            find_cached_model("small", Some(dir.path())),
            Some(dir.path().join("small"))
        );
        assert_eq!(find_cached_model("medium", Some(dir.path())), None);
    }

    #[test]
    fn finds_a_cached_custom_repository_in_its_own_folder() {
        let dir = tempfile::tempdir().unwrap();
        fake_model(dir.path(), "me--whisper-fa");
        assert_eq!(
            find_cached_model("me/whisper-fa", Some(dir.path())),
            Some(dir.path().join("me--whisper-fa"))
        );
    }

    #[test]
    fn lists_only_complete_custom_models_in_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        fake_model(dir.path(), "small");
        fake_model(dir.path(), "me--whisper-fa");
        fake_model(dir.path(), "other--model_v2--int8");
        fake_model(dir.path(), "broken--model");
        std::fs::remove_file(dir.path().join("broken--model/model.bin")).unwrap();
        std::fs::create_dir_all(dir.path().join("empty--folder")).unwrap();
        std::fs::create_dir_all(dir.path().join("stray")).unwrap();
        assert_eq!(
            downloaded_custom_models(Some(dir.path())),
            vec![
                "me/whisper-fa".to_string(),
                "other/model_v2--int8".to_string()
            ]
        );
    }

    #[test]
    fn saves_and_reads_manual_model_tags() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_model_tags(dir.path()).is_empty());
        let tags = parse_model_tags(" Persian, fast, Persian , ,\n offline ");
        assert_eq!(tags, vec!["Persian", "fast", "offline"]);
        write_model_tags(dir.path(), &tags).unwrap();
        assert_eq!(read_model_tags(dir.path()), tags);
        write_model_tags(dir.path(), &[]).unwrap();
        assert!(read_model_tags(dir.path()).is_empty());
        assert!(!dir.path().join(MODEL_TAGS_FILE).exists());
    }

    #[test]
    fn keeps_tags_for_a_custom_model_until_it_is_downloaded() {
        let dir = tempfile::tempdir().unwrap();
        let tags = vec!["Persian".to_string(), "fast".to_string()];
        save_model_tags("me/whisper-fa", Some(dir.path()), &tags).unwrap();
        assert!(downloaded_custom_models(Some(dir.path())).is_empty());
        let model_dir = dir.path().join("me--whisper-fa");
        assert_eq!(read_model_tags(&model_dir), tags);
        assert_eq!(load_model_tags("me/whisper-fa", Some(dir.path())), tags);
        assert!(load_model_tags("bad model", Some(dir.path())).is_empty());
        fake_model(dir.path(), "me--whisper-fa");
        assert_eq!(
            downloaded_custom_models(Some(dir.path())),
            vec!["me/whisper-fa"]
        );
        assert_eq!(read_model_tags(&model_dir), tags);
    }

    #[test]
    fn a_model_missing_a_required_file_is_not_cached() {
        let dir = tempfile::tempdir().unwrap();
        fake_model(dir.path(), "small");
        std::fs::remove_file(dir.path().join("small/model.bin")).unwrap();
        assert!(!is_model_cached("small", dir.path()));
    }

    #[test]
    fn picks_only_the_files_a_model_needs() {
        for name in [
            "config.json",
            "model.bin",
            "vocabulary.txt",
            "vocabulary.json",
        ] {
            assert!(wanted(name), "{name}");
        }
        for name in [
            "README.md",
            "vocabulary",
            "vocabulary.",
            "sub/model.bin",
            "model.bin.part",
        ] {
            assert!(!wanted(name), "{name}");
        }
    }

    /// Serves `routes` over plain HTTP on a free local port.
    struct Server {
        endpoint: String,
        requests: Arc<AtomicUsize>,
    }

    fn serve(routes: HashMap<String, Vec<u8>>) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let routes = Arc::new(Mutex::new(routes));
        let counter = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                counter.fetch_add(1, Ordering::SeqCst);
                let routes = routes.clone();
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(&stream);
                    let mut request_line = String::new();
                    reader.read_line(&mut request_line).unwrap();
                    loop {
                        let mut header = String::new();
                        reader.read_line(&mut header).unwrap();
                        if header.trim().is_empty() {
                            break;
                        }
                    }
                    let path = request_line.split_whitespace().nth(1).unwrap_or("/");
                    let path = path.split('?').next().unwrap();
                    let body = routes.lock().unwrap().get(path).cloned();
                    let mut stream = &stream;
                    match body {
                        // A body that starts with this marker is a redirect.
                        Some(body) if body.starts_with(b"REDIRECT ") => {
                            let target = String::from_utf8_lossy(&body[9..]).into_owned();
                            let head = format!(
                                "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(head.as_bytes());
                        }
                        Some(body) => {
                            let head = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                body.len()
                            );
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(&body);
                        }
                        None => {
                            let _ = stream.write_all(
                                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                            );
                        }
                    }
                });
            }
        });
        Server { endpoint, requests }
    }

    fn repository_routes(extra_files: &[(&str, usize)]) -> HashMap<String, Vec<u8>> {
        let files: Vec<(&str, usize)> = [
            ("config.json", 20),
            ("model.bin", 3 << 20),
            ("tokenizer.json", 30),
            ("preprocessor_config.json", 35),
            ("vocabulary.txt", 40),
            ("README.md", 50),
        ]
        .into_iter()
        .chain(extra_files.iter().copied())
        .collect();

        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(name, size)| serde_json::json!({"rfilename": name, "size": size}))
            .collect();
        let mut routes = HashMap::new();
        routes.insert(
            "/api/models/Systran/faster-whisper-small".to_string(),
            serde_json::json!({ "siblings": siblings })
                .to_string()
                .into_bytes(),
        );
        for (name, size) in files {
            routes.insert(
                format!("/Systran/faster-whisper-small/resolve/main/{name}"),
                vec![b'a'; size],
            );
        }
        routes
    }

    fn plain_agent() -> ureq::Agent {
        // Tests talk to localhost, so ignore any proxy from the environment.
        ureq::Agent::config_builder().proxy(None).build().into()
    }

    #[test]
    fn downloads_the_needed_files_then_reuses_them() {
        let server = serve(repository_routes(&[]));
        let cache = tempfile::tempdir().unwrap();
        let mut events = Vec::new();

        let path = ensure_model_from(
            &server.endpoint,
            &plain_agent(),
            "small",
            &mut |event| events.push(event),
            &CancelToken::new(),
            Some(cache.path()),
            &[],
        )
        .unwrap();

        assert_eq!(path, cache.path().join("small"));
        let mut names: Vec<String> = std::fs::read_dir(&path)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "config.json",
                "model.bin",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.txt"
            ]
        );
        assert_eq!(
            std::fs::metadata(path.join("model.bin")).unwrap().len(),
            3 << 20
        );

        let progress: Vec<(f64, Option<f64>)> = events
            .iter()
            .filter_map(|event| match event {
                Event::Progress {
                    completed,
                    total,
                    unit,
                    ..
                } if unit == "B" => Some((*completed, *total)),
                _ => None,
            })
            .collect();
        let total = (20 + 30 + 35 + 40 + (3 << 20)) as f64;
        assert_eq!(progress.first(), Some(&(0.0, Some(total))));
        assert_eq!(progress.last(), Some(&(total, Some(total))));
        assert!(
            progress.len() > 3,
            "progress should be reported along the way"
        );

        let requests = server.requests.load(Ordering::SeqCst);
        let mut events = Vec::new();
        ensure_model_from(
            &server.endpoint,
            &plain_agent(),
            "small",
            &mut |event| events.push(event),
            &CancelToken::new(),
            Some(cache.path()),
            &[],
        )
        .unwrap();
        assert_eq!(server.requests.load(Ordering::SeqCst), requests);
        assert!(matches!(&events[0], Event::Log(text) if text.contains("Using cached")));
    }

    #[test]
    fn cancelling_stops_the_download_and_leaves_no_partial_file() {
        let server = serve(repository_routes(&[]));
        let cache = tempfile::tempdir().unwrap();
        let cancel = CancelToken::new();
        let trigger = cancel.clone();

        let result = ensure_model_from(
            &server.endpoint,
            &plain_agent(),
            "small",
            &mut |event| {
                if let Event::Progress { completed, .. } = event
                    && completed > (1 << 20) as f64
                {
                    trigger.cancel();
                }
            },
            &cancel,
            Some(cache.path()),
            &[],
        );

        assert!(matches!(result, Err(ModelError::Cancelled)));
        let leftovers: Vec<_> = std::fs::read_dir(cache.path().join("small"))
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect();
        assert!(
            !leftovers.iter().any(|name| name.ends_with(".part")),
            "{leftovers:?}"
        );
        assert!(!is_model_cached("small", cache.path()));
    }

    #[test]
    fn follows_the_redirect_hugging_face_sends_to_its_cdn() {
        let mut routes = repository_routes(&[]);
        // The real site answers a file request with a 302 to another server.
        let big = routes
            .remove("/Systran/faster-whisper-small/resolve/main/model.bin")
            .unwrap();
        routes.insert("/cdn/abc123".into(), big);
        routes.insert(
            "/Systran/faster-whisper-small/resolve/main/model.bin".into(),
            b"REDIRECT /cdn/abc123".to_vec(),
        );
        let server = serve(routes);
        let cache = tempfile::tempdir().unwrap();

        let path = ensure_model_from(
            &server.endpoint,
            &plain_agent(),
            "small",
            &mut |_| {},
            &CancelToken::new(),
            Some(cache.path()),
            &[],
        )
        .unwrap();
        assert_eq!(
            std::fs::metadata(path.join("model.bin")).unwrap().len(),
            3 << 20
        );
    }

    #[test]
    fn a_repository_without_a_required_file_is_reported() {
        let mut routes = repository_routes(&[]);
        let listing = serde_json::json!({"siblings": [{"rfilename": "config.json", "size": 20}]});
        routes.insert(
            "/api/models/Systran/faster-whisper-small".into(),
            listing.to_string().into_bytes(),
        );
        let server = serve(routes);
        let cache = tempfile::tempdir().unwrap();

        let result = ensure_model_from(
            &server.endpoint,
            &plain_agent(),
            "small",
            &mut |_| {},
            &CancelToken::new(),
            Some(cache.path()),
            &[],
        );
        let message = result.as_ref().unwrap_err().to_string();
        assert!(message.contains("CTranslate2"), "{message}");
        assert!(matches!(result, Err(ModelError::Incomplete(name)) if name == "model.bin"));
    }

    const WHISPER_CONFIG: &str = r#"{"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"], "num_mel_bins": 128}"#;
    const MISSING_CONVERTER: &[(&str, &[&str])] = &[("whispry-no-such-converter", &[])];

    /// A Transformers repository: no `model.bin`, just checkpoint files.
    fn transformers_routes(config: &str, files: &[&str]) -> HashMap<String, Vec<u8>> {
        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|name| serde_json::json!({"rfilename": name, "size": 10}))
            .collect();
        HashMap::from([
            (
                "/api/models/me/whisper-fa".to_string(),
                serde_json::json!({ "siblings": siblings })
                    .to_string()
                    .into_bytes(),
            ),
            (
                "/me/whisper-fa/resolve/main/config.json".to_string(),
                config.as_bytes().to_vec(),
            ),
        ])
    }

    const WHISPER_FILES: &[&str] = &[
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "README.md",
    ];

    fn ensure_custom(
        server: &Server,
        cache: &Path,
        converters: &[(&str, &[&str])],
    ) -> Result<PathBuf, ModelError> {
        ensure_model_from(
            &server.endpoint,
            &plain_agent(),
            "me/whisper-fa",
            &mut |_| {},
            &CancelToken::new(),
            Some(cache),
            converters,
        )
    }

    /// A stand-in for the CTranslate2 converter, run as `sh -c SCRIPT sh <args>`.
    /// It writes the files a conversion produces and logs each call.
    #[cfg(unix)]
    const FAKE_CONVERTER: &str = r#"
out=
while [ $# -gt 0 ]; do
  [ "$1" = --output_dir ] && out="$2"
  shift
done
mkdir -p "$out"
for f in config.json model.bin tokenizer.json; do echo x > "$out/$f"; done
echo called >> "$(dirname "$out")/calls"
"#;

    #[cfg(unix)]
    #[test]
    fn a_transformers_whisper_repository_is_converted_once() {
        let server = serve(transformers_routes(WHISPER_CONFIG, WHISPER_FILES));
        let cache = tempfile::tempdir().unwrap();
        let converters: &[(&str, &[&str])] = &[("sh", &["-c", FAKE_CONVERTER, "sh"])];

        let path = ensure_custom(&server, cache.path(), converters).unwrap();

        assert_eq!(path, cache.path().join("me--whisper-fa"));
        assert!(is_model_cached("me/whisper-fa", cache.path()));
        assert!(!cache.path().join("me--whisper-fa.converting").exists());
        // The mel band count comes from the model's own config.
        let settings: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path.join(PREPROCESSOR_CONFIG)).unwrap())
                .unwrap();
        assert_eq!(settings["feature_size"], 128);
        // Only the listing and config.json were fetched; the converter does the rest.
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);

        let calls = || std::fs::read_to_string(cache.path().join("calls")).unwrap();
        assert_eq!(calls().lines().count(), 1);
        ensure_custom(&server, cache.path(), MISSING_CONVERTER).unwrap();
        assert_eq!(calls().lines().count(), 1, "the cached model is reused");
    }

    #[cfg(unix)]
    #[test]
    fn a_failed_conversion_leaves_nothing_behind_and_shows_the_reason() {
        let server = serve(transformers_routes(WHISPER_CONFIG, WHISPER_FILES));
        let cache = tempfile::tempdir().unwrap();
        // sh sees `--model me/whisper-fa --output_dir DIR`, so $4 is the output folder.
        let converters: &[(&str, &[&str])] = &[(
            "sh",
            &["-c", "mkdir -p \"$4\"; echo boom >&2; exit 3", "sh"],
        )];

        let result = ensure_custom(&server, cache.path(), converters);

        let message = result.unwrap_err().to_string();
        assert!(message.contains("boom"), "{message}");
        assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_python_without_the_converter_counts_as_not_installed() {
        let server = serve(transformers_routes(WHISPER_CONFIG, WHISPER_FILES));
        let cache = tempfile::tempdir().unwrap();
        let converters: &[(&str, &[&str])] = &[(
            "sh",
            &[
                "-c",
                "echo \"No module named 'ctranslate2'\" >&2; exit 1",
                "sh",
            ],
        )];

        let result = ensure_custom(&server, cache.path(), converters);
        assert!(matches!(result, Err(ModelError::ConverterMissing(_))));
    }

    #[cfg(unix)]
    #[test]
    fn the_next_converter_is_tried_when_one_is_not_installed() {
        let server = serve(transformers_routes(WHISPER_CONFIG, WHISPER_FILES));
        let cache = tempfile::tempdir().unwrap();
        let stub = "echo 'Python was not found; run without arguments to install' >&2; exit 9";
        let converters: &[(&str, &[&str])] = &[
            ("sh", &["-c", stub, "sh"]),
            ("whispry-no-such-converter", &[]),
            ("sh", &["-c", FAKE_CONVERTER, "sh"]),
        ];

        let path = ensure_custom(&server, cache.path(), converters).unwrap();
        assert!(is_model_cached("me/whisper-fa", cache.path()), "{path:?}");
    }

    #[test]
    fn a_missing_converter_says_how_to_install_it() {
        let server = serve(transformers_routes(WHISPER_CONFIG, WHISPER_FILES));
        let cache = tempfile::tempdir().unwrap();

        let result = ensure_custom(&server, cache.path(), MISSING_CONVERTER);

        let message = result.unwrap_err().to_string();
        assert!(message.contains("pip install"), "{message}");
        assert!(message.contains("me/whisper-fa"), "{message}");
        assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);
    }

    #[test]
    fn a_model_that_is_not_whisper_is_rejected_before_converting() {
        let config =
            r#"{"model_type": "qwen3_asr", "architectures": ["Qwen3ASRForConditionalGeneration"]}"#;
        // Like Qwen3-ASR: sharded weights and no tokenizer.json.
        let files = [
            "config.json",
            "model.safetensors.index.json",
            "model-00001-of-00002.safetensors",
        ];
        let server = serve(transformers_routes(config, &files));
        let cache = tempfile::tempdir().unwrap();

        let result = ensure_custom(&server, cache.path(), MISSING_CONVERTER);

        assert!(matches!(result, Err(ModelError::NotWhisper(kind)) if kind == "qwen3_asr"));
        assert_eq!(server.requests.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn a_checkpoint_without_a_tokenizer_cannot_be_converted() {
        let files = ["config.json", "model.safetensors"];
        let server = serve(transformers_routes(WHISPER_CONFIG, &files));
        let cache = tempfile::tempdir().unwrap();

        let result = ensure_custom(&server, cache.path(), MISSING_CONVERTER);

        assert!(matches!(result, Err(ModelError::Incomplete(name)) if name == "tokenizer.json"));
    }

    #[test]
    fn whisper_configs_are_recognized_and_give_their_mel_bands() {
        let bins = |config: &str| whisper_mel_bins("me/model", config).ok();
        assert_eq!(bins(WHISPER_CONFIG), Some(128));
        assert_eq!(bins(r#"{"model_type": "whisper"}"#), Some(80));
        assert_eq!(
            bins(r#"{"architectures": ["WhisperForConditionalGeneration"]}"#),
            Some(80)
        );
        assert_eq!(
            bins(r#"{"model_type": "whisper", "num_mel_bins": 80}"#),
            Some(80)
        );
        assert_eq!(bins(r#"{"model_type": "bert"}"#), None);
        assert_eq!(bins("not json"), None);
    }

    #[test]
    fn a_failing_server_is_a_network_error_and_unknown_models_are_rejected() {
        let server = serve(HashMap::new());
        let cache = tempfile::tempdir().unwrap();
        let ensure = |model: &str| {
            ensure_model_from(
                &server.endpoint,
                &plain_agent(),
                model,
                &mut |_| {},
                &CancelToken::new(),
                Some(cache.path()),
                &[],
            )
        };
        assert!(matches!(ensure("small"), Err(ModelError::Network(_))));
        assert!(matches!(ensure("huge"), Err(ModelError::Unknown(_))));
    }
}
