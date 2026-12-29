use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::Sender;
use std::time::Duration;

use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use whispry_core::cancel::{CancelToken, JobCancelled};
use whispry_core::config::{DeviceChoice, JobConfig, validate_config};
use whispry_core::engine::EngineError;
use whispry_core::events::{Event, Stage};
use whispry_core::ffmpeg::FFmpeg;
use whispry_core::platform::{Os, SystemInfo, cuda_option, detect_cpu};
use whispry_core::transcriber::{JobError, JobSummary};

use super::app::App;
use super::services::{JobMessage, Services};
use super::setup::normalize_path;

struct FakeServices {
    system: SystemInfo,
    downloaded: Vec<&'static str>,
    custom_downloaded: Vec<&'static str>,
    tags: RefCell<HashMap<String, Vec<String>>>,
}

impl FakeServices {
    fn new(gpus: usize) -> Self {
        FakeServices {
            system: SystemInfo {
                os: Os::Linux,
                os_label: "Linux (test)".into(),
                cpu_threads: 4,
                devices: vec![cuda_option(Os::Linux, Ok(gpus), &[], true), detect_cpu()],
            },
            downloaded: vec!["small"],
            custom_downloaded: Vec::new(),
            tags: RefCell::new(HashMap::new()),
        }
    }
}

impl Services for FakeServices {
    fn system(&self) -> &SystemInfo {
        &self.system
    }
    fn is_model_downloaded(&self, model: &str) -> bool {
        self.downloaded.contains(&model) || self.custom_downloaded.contains(&model)
    }
    fn downloaded_custom_models(&self) -> Vec<String> {
        self.custom_downloaded
            .iter()
            .map(|model| (*model).to_string())
            .collect()
    }
    fn model_tags(&self, model: &str) -> Vec<String> {
        self.tags.borrow().get(model).cloned().unwrap_or_default()
    }
    fn set_model_tags(&self, model: &str, tags: &[String]) -> Result<(), String> {
        if tags.is_empty() {
            self.tags.borrow_mut().remove(model);
        } else {
            self.tags
                .borrow_mut()
                .insert(model.to_string(), tags.to_vec());
        }
        Ok(())
    }
    fn validate(&self, config: &JobConfig) -> Vec<String> {
        validate_config(config)
    }
    fn find_ffmpeg(&self) -> Option<FFmpeg> {
        FFMPEG_INSTALLED.get().then(|| FFmpeg {
            ffmpeg: "ffmpeg".into(),
            ffprobe: None,
        })
    }
    fn ffmpeg_install_steps(&self) -> Vec<String> {
        vec![
            "Run:  sudo apt install ffmpeg".into(),
            "Check with:  ffmpeg -version".into(),
        ]
    }
    fn start_job(&self, config: JobConfig, cancel: CancelToken, sender: Sender<JobMessage>) {
        STARTED.with(|started| {
            started.borrow_mut().push(Started {
                config,
                cancel,
                sender,
            })
        });
    }
}

/// A job the app asked the fake to run. The test plays the job's part by
/// sending messages through `sender`.
struct Started {
    config: JobConfig,
    cancel: CancelToken,
    sender: Sender<JobMessage>,
}

thread_local! {
    static FFMPEG_INSTALLED: Cell<bool> = const { Cell::new(true) };
    // Each test runs on its own thread, so each sees only its own jobs.
    static STARTED: RefCell<Vec<Started>> = const { RefCell::new(Vec::new()) };
}

fn jobs_started() -> usize {
    STARTED.with(|started| started.borrow().len())
}

fn last_started() -> JobConfig {
    STARTED.with(|started| {
        started
            .borrow()
            .last()
            .expect("no job was started")
            .config
            .clone()
    })
}

fn last_cancel() -> CancelToken {
    STARTED.with(|started| started.borrow().last().unwrap().cancel.clone())
}

fn send(message: JobMessage) {
    STARTED.with(|started| {
        started
            .borrow()
            .last()
            .unwrap()
            .sender
            .send(message)
            .unwrap()
    });
}

fn send_event(event: Event) {
    send(JobMessage::Event(event));
}

fn press(app: &mut App, code: KeyCode) {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE));
}

fn ctrl(app: &mut App, c: char) {
    app.on_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL));
}

fn ctrl_enter(app: &mut App) {
    app.on_key(KeyEvent::new(KeyCode::Enter, KeyModifiers::CONTROL));
}

fn type_text(app: &mut App, text: &str) {
    for c in text.chars() {
        press(app, KeyCode::Char(c));
    }
}

fn screen(app: &App, width: u16, height: u16) -> String {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let buffer = terminal.backend().buffer();
    (0..height)
        .map(|y| {
            (0..width)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// An app with a real (empty) audio file typed into the file field.
fn app_with_file(services: FakeServices) -> (App, tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("talk.mp3");
    std::fs::write(&audio, b"").unwrap();
    (
        App::new(Box::new(services), Some(audio.clone())),
        dir,
        audio,
    )
}

#[test]
fn the_screen_shows_the_machine_and_every_choice() {
    let app = App::new(Box::new(FakeServices::new(0)), None);
    let text = screen(&app, 100, 30);
    for expected in [
        "Whispry",
        "Linux (test)",
        "no GPU",
        "File",
        "Model",
        "Language",
        "Small (downloaded)",
        "Auto-detect",
        "Auto  uses CPU",
        "No NVIDIA GPU found",
        "Start transcription",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
    }
}

#[test]
fn auto_names_the_gpu_when_there_is_one() {
    let app = App::new(Box::new(FakeServices::new(1)), None);
    let text = screen(&app, 100, 30);
    assert!(text.contains("uses NVIDIA GPU (CUDA)"), "{text}");
    assert!(text.contains("GPU ready"), "{text}");
}

#[test]
fn starting_returns_the_defaults_for_a_valid_file() {
    let (mut app, _dir, audio) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 's');
    let config = last_started();
    assert_eq!(config.audio, audio);
    assert_eq!(config.model, "small");
    assert_eq!(config.language, None);
    assert_eq!(config.device, DeviceChoice::Auto);
    assert_eq!(config.compute_type, None);
    assert_eq!(config.chunk_minutes, 10.0);
}

#[test]
fn ctrl_enter_starts_from_any_field_with_the_current_choices() {
    let (mut app, _dir, audio) = app_with_file(FakeServices::new(0));
    press(&mut app, KeyCode::Tab); // model
    press(&mut app, KeyCode::Right); // medium
    press(&mut app, KeyCode::Tab); // language
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Right); // Persian
    press(&mut app, KeyCode::BackTab); // back to model
    ctrl_enter(&mut app);
    assert_eq!(jobs_started(), 1);
    let config = last_started();
    assert_eq!(config.audio, audio);
    assert_eq!(config.model, "medium");
    assert_eq!(config.language.as_deref(), Some("fa"));
}

#[test]
fn ctrl_enter_in_a_text_field_starts_instead_of_editing() {
    let (mut app, _dir, audio) = app_with_file(FakeServices::new(0));
    ctrl_enter(&mut app);
    assert_eq!(jobs_started(), 1);
    assert_eq!(last_started().audio, audio);
}

#[test]
fn ctrl_enter_reports_problems_and_stays_on_setup() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    ctrl_enter(&mut app);
    assert_eq!(jobs_started(), 0);
    assert!(screen(&app, 100, 30).contains("Choose a file to transcribe"));
}

#[test]
fn problems_are_listed_and_the_screen_stays() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    ctrl(&mut app, 's');
    assert_eq!(jobs_started(), 0);
    assert!(screen(&app, 100, 30).contains("Choose a file to transcribe"));

    type_text(&mut app, "/nonexistent/talk.mp3");
    ctrl(&mut app, 's');
    assert_eq!(jobs_started(), 0);
    assert!(screen(&app, 100, 30).contains("File not found"));
}

#[test]
fn choices_are_made_with_tab_and_the_arrow_keys() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    press(&mut app, KeyCode::Tab); // model
    press(&mut app, KeyCode::Right); // medium
    press(&mut app, KeyCode::Tab); // language
    press(&mut app, KeyCode::Right);
    press(&mut app, KeyCode::Right); // Persian
    press(&mut app, KeyCode::Tab); // device
    press(&mut app, KeyCode::Right); // CPU
    ctrl(&mut app, 's');
    let config = last_started();
    assert_eq!(config.model, "medium");
    assert_eq!(config.language.as_deref(), Some("fa"));
    assert_eq!(config.device, DeviceChoice::Cpu);
}

#[test]
fn a_custom_repository_can_be_typed_in() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    press(&mut app, KeyCode::Tab); // model
    for _ in 0..4 {
        press(&mut app, KeyCode::Right); // medium, large-v3, turbo, custom
    }
    assert!(screen(&app, 100, 34).contains("Hugging Face repository"));
    ctrl(&mut app, 's');
    assert_eq!(jobs_started(), 0);
    assert!(screen(&app, 100, 34).contains("Enter a Hugging Face repository"));

    press(&mut app, KeyCode::Tab); // the repository field
    type_text(&mut app, "me/my-model");
    ctrl(&mut app, 's');
    assert_eq!(last_started().model, "me/my-model");
}

#[test]
fn downloaded_custom_models_are_listed_and_can_be_chosen() {
    let mut services = FakeServices::new(0);
    services.custom_downloaded = vec![
        "Abol0pati/whisper-large-v3-turbo-persian-ct2",
        "MohammadBeigi/faster-whisper-large-v3-turbo-persian-int8",
    ];
    let (mut app, _dir, _) = app_with_file(services);
    screen(&app, 100, 34);
    click(&mut app, Hit::Setup(super::setup::Field::Model));
    let list = screen(&app, 100, 34);
    for expected in [
        "Built-in",
        "Downloaded custom",
        "Abol0pati/whisper-large-v3-turbo-persian-ct2 (downloaded)",
        "MohammadBeigi/faster-whisper-large-v3-turbo-persian-int8 (downloaded)",
        "Custom (Hugging Face repo)",
    ] {
        assert!(list.contains(expected), "missing {expected:?} in:\n{list}");
    }
    let built_in = list.find("Small (downloaded)").unwrap();
    let downloaded_heading = list.find("Downloaded custom").unwrap();
    let downloaded_model = list
        .find("Abol0pati/whisper-large-v3-turbo-persian-ct2")
        .unwrap();
    assert!(
        built_in < downloaded_heading && downloaded_heading < downloaded_model,
        "{list}"
    );
    // Six built-in models come first, then the downloaded custom ones.
    click(&mut app, Hit::Choice(6));
    let setup = screen(&app, 100, 34);
    assert!(!setup.contains("Hugging Face repository"), "{setup}");
    assert!(setup.contains("Abol0pati/"), "{setup}");
    ctrl(&mut app, 's');
    assert_eq!(
        last_started().model,
        "Abol0pati/whisper-large-v3-turbo-persian-ct2"
    );
}

#[test]
fn downloaded_models_can_be_tagged_by_hand() {
    let mut services = FakeServices::new(0);
    services.custom_downloaded = vec!["Abol0pati/whisper-large-v3-turbo-persian-ct2"];
    let (mut app, _dir, _) = app_with_file(services);
    screen(&app, 100, 34);
    click(&mut app, Hit::Setup(super::setup::Field::Model));
    screen(&app, 100, 34);
    click(&mut app, Hit::Choice(6));
    let setup = screen(&app, 100, 38);
    assert!(setup.contains("Model tags"), "{setup}");

    click(&mut app, Hit::Setup(super::setup::Field::Tags));
    type_text(&mut app, "Persian, fast");
    assert!(screen(&app, 100, 38).contains("Persian, fast"));

    click(&mut app, Hit::Setup(super::setup::Field::Model));
    let list = screen(&app, 100, 38);
    assert!(
        list.contains("Abol0pati/whisper-large-v3-turbo-persian-ct2 (downloaded) [Persian, fast]"),
        "{list}"
    );
}

#[test]
fn new_custom_models_can_be_tagged_before_download() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    screen(&app, 100, 34);
    click(&mut app, Hit::Setup(super::setup::Field::Model));
    screen(&app, 100, 34);
    click(&mut app, Hit::Choice(6));
    let setup = screen(&app, 100, 40);
    assert!(
        setup.contains("Hugging Face repository") && setup.contains("Model tags"),
        "{setup}"
    );

    click(&mut app, Hit::Setup(super::setup::Field::Custom));
    type_text(&mut app, "me/my-model");
    click(&mut app, Hit::Setup(super::setup::Field::Tags));
    type_text(&mut app, "Persian, fast");
    assert!(screen(&app, 100, 40).contains("Persian, fast"));

    click(&mut app, Hit::Setup(super::setup::Field::Model));
    screen(&app, 100, 40);
    click(&mut app, Hit::Choice(6));
    let setup = screen(&app, 100, 40);
    assert!(
        setup.contains("me/my-model") && setup.contains("Persian, fast"),
        "{setup}"
    );
}

#[test]
fn the_unavailable_gpu_cannot_be_selected() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    for _ in 0..3 {
        press(&mut app, KeyCode::Tab);
    } // device
    press(&mut app, KeyCode::Right); // CPU
    press(&mut app, KeyCode::Right); // would be the GPU; wraps to Auto
    ctrl(&mut app, 's');
    assert_eq!(last_started().device, DeviceChoice::Auto);
}

#[test]
fn the_gpu_can_be_selected_when_available() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(1));
    for _ in 0..3 {
        press(&mut app, KeyCode::Tab);
    }
    press(&mut app, KeyCode::Left); // wraps to the GPU
    ctrl(&mut app, 's');
    assert_eq!(last_started().device, DeviceChoice::Cuda);
}

#[test]
fn advanced_options_open_on_demand_and_set_the_compute_type_and_chunk_length() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    assert!(!screen(&app, 100, 34).contains("Compute type"));
    for _ in 0..4 {
        press(&mut app, KeyCode::Tab);
    } // advanced
    press(&mut app, KeyCode::Enter);
    assert!(screen(&app, 100, 34).contains("Compute type"));
    press(&mut app, KeyCode::Tab); // compute
    press(&mut app, KeyCode::Right); // first real type for the CPU: int8
    press(&mut app, KeyCode::Tab); // chunk
    ctrl(&mut app, 'u');
    type_text(&mut app, "5");
    ctrl(&mut app, 's');
    let config = last_started();
    assert_eq!(config.compute_type.as_deref(), Some("int8"));
    assert_eq!(config.chunk_minutes, 5.0);
}

#[test]
fn a_chunk_length_that_is_not_a_number_is_reported() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    for _ in 0..4 {
        press(&mut app, KeyCode::Tab);
    }
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Tab);
    type_text(&mut app, "x");
    ctrl(&mut app, 's');
    assert_eq!(jobs_started(), 0);
    assert!(screen(&app, 100, 40).contains("must be a number"));
}

#[test]
fn pasting_a_quoted_path_works() {
    let dir = tempfile::tempdir().unwrap();
    let audio = dir.path().join("my talk.mp3");
    std::fs::write(&audio, b"").unwrap();
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    app.on_paste(&format!("\"{}\"\n", audio.display()));
    ctrl(&mut app, 's');
    assert_eq!(last_started().audio, audio);
}

#[test]
fn the_start_button_starts_with_enter() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    press(&mut app, KeyCode::BackTab); // wraps to the start button
    press(&mut app, KeyCode::Enter);
    assert_eq!(jobs_started(), 1);
}

#[test]
fn ctrl_q_and_ctrl_c_quit_without_a_job() {
    for key in ['q', 'c'] {
        let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
        ctrl(&mut app, key);
        assert!(app.is_done());
        assert_eq!(jobs_started(), 0);
    }
}

#[test]
fn paths_lose_quotes_and_expand_the_home_folder() {
    assert_eq!(normalize_path("  \"/a b/c.mp3\" "), Path::new("/a b/c.mp3"));
    assert_eq!(normalize_path("'/a/c.mp3'"), Path::new("/a/c.mp3"));
    assert_eq!(normalize_path("/a/c.mp3"), Path::new("/a/c.mp3"));
    if let Some(home) = std::env::home_dir() {
        assert_eq!(normalize_path("~/x.mp3"), home.join("x.mp3"));
    }
}

#[test]
fn browsing_fills_in_the_chosen_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("lecture.mp3"), b"").unwrap();
    std::fs::write(dir.path().join("notes.txt"), b"").unwrap();
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    app.on_paste(&dir.path().display().to_string());

    ctrl(&mut app, 'o');
    let text = screen(&app, 100, 30);
    assert!(text.contains("Choose a file"), "{text}");
    assert!(
        text.contains("lecture.mp3") && !text.contains("notes.txt"),
        "{text}"
    );

    press(&mut app, KeyCode::Down); // the first entry after ".."
    press(&mut app, KeyCode::Enter);
    assert!(!screen(&app, 100, 30).contains("Choose a file"));
    ctrl(&mut app, 's');
    assert_eq!(last_started().audio, dir.path().join("lecture.mp3"));
}

#[test]
fn cancelling_the_browser_keeps_the_file_field() {
    let (mut app, _dir, audio) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 'o');
    press(&mut app, KeyCode::Esc);
    assert!(!screen(&app, 100, 30).contains("Choose a file"));
    ctrl(&mut app, 's');
    assert_eq!(last_started().audio, audio);
}

#[test]
fn keys_go_to_the_browser_while_it_is_open() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 'o');
    press(&mut app, KeyCode::Tab);
    ctrl(&mut app, 's'); // ignored by the browser, so no job starts
    assert_eq!(jobs_started(), 0);
}

// ----- the run screen -----

fn running_app() -> (App, tempfile::TempDir) {
    let (mut app, dir, _) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 's');
    assert_eq!(jobs_started(), 1);
    (app, dir)
}

fn summary(output: &Path) -> JobSummary {
    JobSummary {
        output: output.to_path_buf(),
        audio_duration: 125.0,
        elapsed: 9.0,
    }
}

fn deliver(app: &mut App) {
    app.poll();
}

#[test]
fn starting_shows_the_run_screen_and_a_cancel_button() {
    let (app, _dir) = running_app();
    let text = screen(&app, 100, 34);
    for expected in [
        "Transcribing",
        "Progress",
        "Transcript",
        "Activity",
        "Cancel",
        "talk.mp3",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
    }
    assert!(!text.contains("Start transcription"));
}

#[test]
fn events_fill_in_the_transcript_the_activity_and_the_progress() {
    let (mut app, _dir) = running_app();
    send_event(Event::StageStarted {
        stage: Stage::Transcribe,
        message: "Transcribing...".into(),
    });
    send_event(Event::LanguageDetected {
        language: "fa".into(),
        probability: 0.93,
    });
    send_event(Event::Progress {
        stage: Stage::Transcribe,
        completed: 30.0,
        total: Some(120.0),
        unit: "s".into(),
    });
    send_event(Event::SegmentReady {
        start: 65.0,
        end: 70.0,
        text: "hello there".into(),
    });
    deliver(&mut app);

    let text = screen(&app, 100, 34);
    assert!(text.contains("[01:05] hello there"), "{text}");
    assert!(text.contains("Language: fa (93%)"), "{text}");
    assert!(text.contains("25%"), "{text}");
    assert!(text.contains("Audio 00:30 / 02:00"), "{text}");
}

#[test]
fn a_finished_job_shows_where_the_text_was_saved() {
    let (mut app, dir) = running_app();
    let output = dir.path().join("talk.txt");
    send(JobMessage::Done(Ok(summary(&output))));
    deliver(&mut app);

    let text = screen(&app, 100, 34);
    assert!(text.contains("Finished"), "{text}");
    assert!(text.contains("Transcribed 02:05 of audio"), "{text}");
    assert!(text.contains("talk.txt"), "{text}");
    assert!(
        text.contains("New transcription") && text.contains("Quit"),
        "{text}"
    );
    assert!(!text.contains("Retry on CPU"));
}

#[test]
fn escape_cancels_and_the_job_reports_where_it_stopped() {
    let (mut app, dir) = running_app();
    press(&mut app, KeyCode::Esc);
    assert!(last_cancel().is_cancelled());
    assert!(screen(&app, 100, 34).contains("Cancelling"));

    let output = dir.path().join("talk.txt");
    send(JobMessage::Done(Err(JobError::Cancelled(JobCancelled {
        output: Some(output.clone()),
        position: 42.0,
    }))));
    deliver(&mut app);
    let text = screen(&app, 100, 34);
    assert!(
        text.contains("Cancelled") && text.contains("saved in"),
        "{text}"
    );
    assert!(!app.is_done());
}

#[test]
fn a_failure_offers_a_retry_on_the_cpu_that_reruns_the_same_job() {
    let (mut app, _dir) = running_app();
    send(JobMessage::Done(Err(JobError::Engine(EngineError::Load {
        device: "cuda".into(),
        message: "out of memory".into(),
    }))));
    deliver(&mut app);
    let text = screen(&app, 100, 34);
    assert!(
        text.contains("Failed") && text.contains("out of memory"),
        "{text}"
    );
    assert!(text.contains("Retry on CPU"), "{text}");

    press(&mut app, KeyCode::Enter); // the first button
    assert_eq!(jobs_started(), 2);
    let retry = last_started();
    assert_eq!(retry.device, DeviceChoice::Cpu);
    assert_eq!(
        retry.audio,
        STARTED.with(|s| s.borrow()[0].config.audio.clone())
    );
    assert!(screen(&app, 100, 34).contains("Transcribing"));
}

#[test]
fn a_failure_on_the_cpu_has_nothing_to_retry() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    for _ in 0..3 {
        press(&mut app, KeyCode::Tab);
    }
    press(&mut app, KeyCode::Right); // CPU
    ctrl(&mut app, 's');
    send(JobMessage::Done(Err(JobError::Engine(
        EngineError::Transcribe("crashed".into()),
    ))));
    deliver(&mut app);
    assert!(!screen(&app, 100, 34).contains("Retry on CPU"));
}

#[test]
fn new_transcription_returns_to_the_setup_screen_with_the_same_choices() {
    let (mut app, dir) = running_app();
    send(JobMessage::Done(Ok(summary(&dir.path().join("talk.txt")))));
    deliver(&mut app);
    press(&mut app, KeyCode::Enter); // "New transcription" is first
    let text = screen(&app, 100, 30);
    assert!(
        text.contains("Start transcription") && text.contains("talk.mp3"),
        "{text}"
    );
}

#[test]
fn quit_ends_the_program_once_the_job_is_over() {
    let (mut app, dir) = running_app();
    send(JobMessage::Done(Ok(summary(&dir.path().join("talk.txt")))));
    deliver(&mut app);
    press(&mut app, KeyCode::Char('q'));
    assert!(app.is_done());
}

#[test]
fn ctrl_q_during_a_job_cancels_it_and_quits_when_it_has_stopped() {
    let (mut app, _dir) = running_app();
    ctrl(&mut app, 'q');
    assert!(last_cancel().is_cancelled());
    assert!(!app.is_done(), "waits for the job to stop");

    send(JobMessage::Done(Err(JobError::Cancelled(JobCancelled {
        output: None,
        position: 0.0,
    }))));
    deliver(&mut app);
    assert!(app.is_done());
}

#[test]
fn a_second_ctrl_q_quits_without_waiting() {
    let (mut app, _dir) = running_app();
    ctrl(&mut app, 'q');
    ctrl(&mut app, 'q');
    assert!(app.is_done());
}

#[test]
fn a_job_thread_that_vanishes_is_reported_as_a_failure() {
    let (mut app, _dir) = running_app();
    STARTED.with(|started| started.borrow_mut().clear()); // drops the sender
    deliver(&mut app);
    assert!(screen(&app, 100, 34).contains("Failed"));
}

#[test]
fn the_time_left_comes_from_the_speed_so_far() {
    use super::run::RunState;
    use std::time::Instant;

    let (sender, receiver) = std::sync::mpsc::channel::<JobMessage>();
    let start = Instant::now();
    let mut run = RunState::new(JobConfig::new("a.mp3"), CancelToken::new(), receiver, start);
    let at = |seconds: u64| start + Duration::from_secs(seconds);

    run.apply(
        &Event::StageStarted {
            stage: Stage::Transcribe,
            message: "Transcribing...".into(),
        },
        at(5),
    );
    run.apply(
        &Event::Progress {
            stage: Stage::Transcribe,
            completed: 40.0,
            total: Some(100.0),
            unit: "s".into(),
        },
        at(25),
    );
    // 40 s of audio in the 20 s since transcription began: 2x, 30 s left.
    assert_eq!(
        run.timing_line(at(25)),
        "Elapsed 00:25 · Audio 00:40 / 01:40 · 2.0x realtime · about 00:30 left"
    );
    // Too early for a trustworthy speed.
    assert_eq!(
        run.timing_line(at(6)),
        "Elapsed 00:06 · Audio 00:40 / 01:40"
    );
    drop(sender);
}

#[test]
fn downloads_show_bytes_instead_of_audio() {
    use super::run::RunState;
    use std::time::Instant;

    let (_sender, receiver) = std::sync::mpsc::channel::<JobMessage>();
    let start = Instant::now();
    let mut run = RunState::new(JobConfig::new("a.mp3"), CancelToken::new(), receiver, start);
    run.apply(
        &Event::Progress {
            stage: Stage::Model,
            completed: 512.0 * 1024.0 * 1024.0,
            total: Some(1024.0 * 1024.0 * 1024.0),
            unit: "B".into(),
        },
        start,
    );
    assert_eq!(run.timing_line(start), "Elapsed 00:00 · 512.0 MB / 1.0 GB");
    assert_eq!(run.ratio(), Some(0.5));
}

#[test]
fn long_lines_wrap_at_the_width() {
    use super::run::wrap;
    assert_eq!(wrap("one two three", 7), ["one two", "three"]);
    assert_eq!(wrap("abcdefghij", 4), ["abcd", "efgh", "ij"]);
    assert_eq!(wrap("", 5), [""]);
}

// ----- the FFmpeg dialog -----

#[test]
fn a_missing_ffmpeg_shows_the_install_steps_instead_of_starting() {
    FFMPEG_INSTALLED.set(false);
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 's');
    assert_eq!(jobs_started(), 0);
    let text = screen(&app, 100, 30);
    for expected in [
        "FFmpeg is needed",
        "sudo apt install ffmpeg",
        "Check again",
        "Close",
    ] {
        assert!(text.contains(expected), "missing {expected:?} in:\n{text}");
    }
}

#[test]
fn checking_again_starts_the_job_once_ffmpeg_is_installed() {
    FFMPEG_INSTALLED.set(false);
    let (mut app, _dir, audio) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 's');

    press(&mut app, KeyCode::Enter); // Check again; still missing
    assert_eq!(jobs_started(), 0);
    assert!(screen(&app, 100, 30).contains("still not found"));

    FFMPEG_INSTALLED.set(true);
    press(&mut app, KeyCode::Enter);
    assert_eq!(jobs_started(), 1);
    assert_eq!(last_started().audio, audio);
    assert!(screen(&app, 100, 30).contains("Transcribing"));
}

#[test]
fn closing_the_dialog_returns_to_the_setup_screen() {
    FFMPEG_INSTALLED.set(false);
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 's');
    press(&mut app, KeyCode::Esc);
    let text = screen(&app, 100, 30);
    assert!(!text.contains("FFmpeg is needed"));
    assert!(text.contains("Start transcription"));
    assert_eq!(jobs_started(), 0);
}

#[test]
fn the_close_button_works_with_tab_and_enter() {
    FFMPEG_INSTALLED.set(false);
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    ctrl(&mut app, 's');
    press(&mut app, KeyCode::Tab);
    press(&mut app, KeyCode::Enter);
    assert!(!screen(&app, 100, 30).contains("FFmpeg is needed"));
}

#[test]
fn a_retry_on_the_cpu_also_checks_for_ffmpeg() {
    let (mut app, _dir) = running_app();
    send(JobMessage::Done(Err(JobError::Engine(
        EngineError::Transcribe("x".into()),
    ))));
    deliver(&mut app);
    FFMPEG_INSTALLED.set(false);
    press(&mut app, KeyCode::Enter); // Retry on CPU
    assert_eq!(jobs_started(), 1);
    assert!(screen(&app, 100, 30).contains("FFmpeg is needed"));
}

#[test]
fn long_activity_lines_are_cut_short_not_wrapped() {
    use super::run::truncate;
    assert_eq!(truncate("short", 10), "short");
    assert_eq!(truncate("a very long line", 8), "a very …");

    let (mut app, _dir) = running_app();
    send_event(Event::Log(format!(
        "Using cached model: {}",
        "x".repeat(200)
    )));
    deliver(&mut app);
    let text = screen(&app, 100, 34);
    assert!(text.contains("Using cached model: xxx"), "{text}");
    assert!(text.contains('…'), "{text}");
}

#[test]
fn browsing_a_bare_file_name_opens_the_current_folder_not_home() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    app.on_paste("Cargo.toml"); // exists in the crate folder the tests run in
    ctrl(&mut app, 'o');
    let cwd = std::env::current_dir().unwrap();
    let text = screen(&app, 140, 30);
    assert!(text.contains(&cwd.display().to_string()), "{text}");
}

#[test]
fn a_finished_job_no_longer_says_it_is_transcribing() {
    let (mut app, dir) = running_app();
    send_event(Event::StageStarted {
        stage: Stage::Transcribe,
        message: "Transcribing...".into(),
    });
    deliver(&mut app);
    assert!(screen(&app, 100, 34).contains("Transcribing..."));
    send(JobMessage::Done(Ok(summary(&dir.path().join("talk.txt")))));
    deliver(&mut app);
    let text = screen(&app, 100, 34);
    // The stage line is the first row inside the progress box.
    let stage_line = text.lines().nth(3).unwrap();
    assert!(stage_line.contains("Done."), "{text}");
    assert!(!stage_line.contains("Transcribing"), "{text}");
}

#[test]
fn a_system_without_a_gpu_never_hints_at_downloads() {
    for os in [Os::Linux, Os::Windows, Os::MacOs] {
        let option = cuda_option(os, Ok(0), &[], true);
        let reason = option
            .reason
            .expect("the GPU is unavailable")
            .to_lowercase();
        assert!(!reason.contains("download"), "{reason}");
        assert!(!reason.contains("cuda edition"), "{reason}");
        assert_eq!(option.gpu_hint, None);
    }
    // And the setup screen shows that reason.
    let app = App::new(Box::new(FakeServices::new(0)), None);
    let text = screen(&app, 100, 30);
    assert!(text.contains("No NVIDIA GPU found"));
    assert!(!text.to_lowercase().contains("download gpu"));
}

// ----- mouse -----

use ratatui::crossterm::event::{MouseButton, MouseEvent, MouseEventKind};

use super::theme::{Hit, rect_of};

thread_local! {
    static CLOCK: (std::time::Instant, Cell<u32>) = (std::time::Instant::now(), Cell::new(0));
}

/// A moment `ms` later than the last one asked for.
fn later(ms: u32) -> std::time::Instant {
    CLOCK.with(|(start, passed)| {
        passed.set(passed.get() + ms);
        *start + Duration::from_millis(u64::from(passed.get()))
    })
}

fn click_at(app: &mut App, hit: Hit, ms_later: u32) {
    let rect = rect_of(hit).unwrap_or_else(|| panic!("{hit:?} is not on screen"));
    app.on_mouse_at(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: rect.x + rect.width / 2,
            row: rect.y + rect.height / 2,
            modifiers: KeyModifiers::NONE,
        },
        later(ms_later),
    );
}

/// Click the middle of whatever `hit` was last drawn as, well after any
/// earlier click.
fn click(app: &mut App, hit: Hit) {
    click_at(app, hit, 1000);
}

#[test]
fn clicking_start_begins_the_job() {
    let (mut app, _dir, _audio) = app_with_file(FakeServices::new(0));
    FFMPEG_INSTALLED.set(true);
    let before = jobs_started();
    screen(&app, 100, 34);
    click(&mut app, Hit::Setup(super::setup::Field::Start));
    assert_eq!(jobs_started(), before + 1);
    assert!(screen(&app, 100, 34).contains("Transcribing"));
}

#[test]
fn clicking_an_arrow_changes_the_choice() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    screen(&app, 100, 34);
    click(&mut app, Hit::Arrow(super::setup::Field::Model, true));
    let text = screen(&app, 100, 34);
    assert!(!text.contains("Small (downloaded)"), "{text}");
}

#[test]
fn clicking_the_picker_selects_then_opens_and_outside_closes() {
    let (mut app, dir, audio) = app_with_file(FakeServices::new(0));
    screen(&app, 100, 34);
    click(&mut app, Hit::Browse);
    let text = screen(&app, 100, 34);
    assert!(
        text.contains("Choose a file") && text.contains("talk.mp3"),
        "{text}"
    );
    let row = (0..9)
        .map(Hit::PickerRow)
        .find(|hit| {
            rect_of(*hit).is_some() && {
                let r = rect_of(*hit).unwrap();
                text.lines()
                    .nth(r.y as usize)
                    .is_some_and(|l| l.contains("talk.mp3"))
            }
        })
        .expect("the file is listed");
    // The file starts highlighted, so one click opens it.
    click(&mut app, row);
    let text = screen(&app, 100, 34);
    assert!(!text.contains("Choose a file"), "{text}");
    assert!(text.contains(&audio.display().to_string()) || text.contains("talk.mp3"));

    click(&mut app, Hit::Browse);
    screen(&app, 100, 34);
    app.on_mouse_at(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        },
        later(1000),
    );
    assert!(!screen(&app, 100, 34).contains("Choose a file"));
    drop(dir);
}

#[test]
fn clicking_a_run_button_works() {
    let (mut app, dir) = running_app();
    send(JobMessage::Done(Ok(summary(&dir.path().join("talk.txt")))));
    deliver(&mut app);
    screen(&app, 100, 34);
    click(&mut app, Hit::Run(super::run::Button::New));
    let text = screen(&app, 100, 34);
    assert!(text.contains("Start transcription"), "{text}");
}

#[test]
fn a_double_click_on_a_button_acts_once() {
    // Retry on CPU and Cancel share a spot; the second click must not hit Cancel.
    let (mut app, _dir) = running_app();
    send(JobMessage::Done(Err(JobError::Engine(EngineError::Load {
        device: "cuda".into(),
        message: "out of memory".into(),
    }))));
    deliver(&mut app);
    screen(&app, 100, 34);
    let before = jobs_started();
    click_at(&mut app, Hit::Run(super::run::Button::RetryOnCpu), 1000);
    screen(&app, 100, 34);
    click_at(&mut app, Hit::Run(super::run::Button::Cancel), 100);
    assert_eq!(jobs_started(), before + 1);
    assert!(!last_cancel().is_cancelled());
}

#[test]
fn a_double_click_on_browse_keeps_the_picker_open() {
    let (mut app, _dir, _audio) = app_with_file(FakeServices::new(0));
    screen(&app, 100, 34);
    click_at(&mut app, Hit::Browse, 1000);
    screen(&app, 100, 34);
    app.on_mouse_at(
        MouseEvent {
            kind: MouseEventKind::Down(MouseButton::Left),
            column: 95,
            row: 7,
            modifiers: KeyModifiers::NONE,
        },
        later(100),
    );
    assert!(screen(&app, 100, 34).contains("Choose a file"));
}

#[test]
fn the_picker_does_not_scroll_under_a_click() {
    let dir = tempfile::tempdir().unwrap();
    for i in 0..40 {
        std::fs::write(dir.path().join(format!("clip{i:02}.mp3")), b"").unwrap();
    }
    let mut app = App::new(
        Box::new(FakeServices::new(0)),
        Some(dir.path().join("clip00.mp3")),
    );
    screen(&app, 100, 34);
    click(&mut app, Hit::Browse);
    screen(&app, 100, 34);
    for _ in 0..39 {
        press(&mut app, KeyCode::Down);
    }
    let before = screen(&app, 100, 34);
    let row = before
        .lines()
        .position(|l| l.contains("clip20.mp3"))
        .expect("clip20 is visible");
    click(&mut app, Hit::PickerRow(21)); // ".." is row 0
    let after = screen(&app, 100, 34);
    assert_eq!(
        after.lines().position(|l| l.contains("clip20.mp3")),
        Some(row),
        "{after}"
    );
}

#[test]
fn the_setup_screen_fits_a_standard_80x24_terminal() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    for _ in 0..4 {
        press(&mut app, KeyCode::Tab);
    }
    press(&mut app, KeyCode::Enter); // open Advanced
    let text = screen(&app, 80, 24);
    assert!(text.contains("Minutes per chunk"), "{text}");
    assert!(text.contains("Start transcription"), "{text}");
}

#[test]
fn question_mark_opens_help_and_escape_closes_it() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    // Typing "?" in the File field must still type.
    press(&mut app, KeyCode::Char('?'));
    assert!(!screen(&app, 100, 34).contains("Anywhere"));
    press(&mut app, KeyCode::Tab); // Model: not a text field
    press(&mut app, KeyCode::Char('?'));
    let text = screen(&app, 100, 40);
    assert!(
        text.contains("Anywhere") && text.contains("File browser"),
        "{text}"
    );
    press(&mut app, KeyCode::Esc);
    assert!(!screen(&app, 100, 40).contains("Anywhere"));
    press(&mut app, KeyCode::F(1));
    assert!(screen(&app, 100, 40).contains("Ctrl+T"));
    click(&mut app, Hit::HelpClose);
    assert!(!screen(&app, 100, 40).contains("Ctrl+T"));
}

#[test]
fn the_help_chip_can_be_clicked() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    screen(&app, 100, 34);
    click(&mut app, Hit::Help);
    assert!(screen(&app, 100, 40).contains("Anywhere"));
}

#[test]
fn ctrl_t_and_the_theme_chip_change_the_theme() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    let before = screen(&app, 100, 34);
    ctrl(&mut app, 't');
    let after = screen(&app, 100, 34);
    assert_ne!(before, after);
}

#[test]
fn the_theme_chip_opens_a_list_that_previews_and_esc_undoes() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    let before = super::theme::theme_name();
    screen(&app, 100, 34);
    click(&mut app, Hit::Theme);
    assert!(screen(&app, 100, 34).contains("Solarized"));
    press(&mut app, KeyCode::Down);
    assert_ne!(super::theme::theme_name(), before);
    press(&mut app, KeyCode::Esc);
    assert_eq!(super::theme::theme_name(), before);

    screen(&app, 100, 34); // redraw, so the click targets are the closed screen's
    click(&mut app, Hit::Theme);
    screen(&app, 100, 34);
    click(&mut app, Hit::Choice(3));
    assert_eq!(super::theme::theme_name(), "Forest");
    assert!(!screen(&app, 100, 34).contains("Solarized"));
}

#[test]
fn the_quit_chip_quits() {
    let mut app = App::new(Box::new(FakeServices::new(0)), None);
    screen(&app, 100, 34);
    click(&mut app, Hit::Quit);
    assert!(app.is_done());
}

#[test]
fn clicking_a_model_name_opens_the_list_and_a_row_chooses_it() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    screen(&app, 100, 34);
    click(&mut app, Hit::Setup(super::setup::Field::Model));
    assert!(screen(&app, 100, 34).contains("Large-v3-turbo"));
    click(&mut app, Hit::Choice(4));
    screen(&app, 100, 34);
    ctrl(&mut app, 's');
    assert_eq!(last_started().model, "large-v3");
}

#[test]
fn enter_opens_the_language_list_and_the_keys_choose() {
    let (mut app, _dir, _) = app_with_file(FakeServices::new(0));
    press(&mut app, KeyCode::Tab); // model
    press(&mut app, KeyCode::Tab); // language
    press(&mut app, KeyCode::Enter);
    press(&mut app, KeyCode::Down);
    press(&mut app, KeyCode::Down); // Persian
    press(&mut app, KeyCode::Enter);
    ctrl(&mut app, 's');
    assert_eq!(last_started().language.as_deref(), Some("fa"));
}

#[test]
fn the_picker_can_climb_to_the_root_and_jump_home() {
    let dir = tempfile::tempdir().unwrap();
    let nested = dir.path().join("a").join("b");
    std::fs::create_dir_all(&nested).unwrap();
    let mut picker = super::file_picker::PickerState::open(&nested);
    let mut depth = 0;
    while picker.entries().first().is_some_and(|e| e.name == "..") && depth < 64 {
        picker.handle_key(&KeyEvent::from(KeyCode::Backspace));
        depth += 1;
    }
    assert!(depth >= 3, "climbed only {depth} levels");
    // From the top, `/` stays there and `~` goes home.
    picker.handle_key(&KeyEvent::from(KeyCode::Char('/')));
    assert!(picker.entries().iter().all(|e| e.name != ".."));
    if std::env::home_dir().is_some() {
        picker.handle_key(&KeyEvent::from(KeyCode::Char('~')));
        assert_eq!(
            picker.entries().first().map(|e| e.name.as_str()),
            Some("..")
        );
    }
}

#[test]
fn clicking_a_folder_in_the_path_goes_there() {
    let dir = tempfile::tempdir().unwrap();
    let nested = dir.path().join("a").join("b");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(nested.join("x.mp3"), b"").unwrap();
    let mut app = App::new(Box::new(FakeServices::new(0)), Some(nested.join("x.mp3")));
    screen(&app, 120, 34);
    click(&mut app, Hit::Browse);
    screen(&app, 120, 34);
    click(&mut app, Hit::PickerCrumb(0)); // the root
    let text = screen(&app, 120, 34);
    assert!(!text.contains("x.mp3"), "{text}");
}

/// Every cell of the screen, as (background, text).
fn cells(app: &App, width: u16, height: u16) -> Vec<(ratatui::style::Color, String)> {
    let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
    terminal.draw(|frame| app.render(frame)).unwrap();
    let buffer = terminal.backend().buffer();
    (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| (buffer[(x, y)].bg, buffer[(x, y)].symbol().to_string()))
        .collect()
}

#[test]
fn every_theme_paints_the_whole_screen_including_popups() {
    let (mut app, _dir, _audio) = app_with_file(FakeServices::new(0));
    for _ in 0..super::theme::THEMES.len() {
        ctrl(&mut app, 't');
        let want = super::theme::bg();
        for (label, setup) in [("setup", true), ("picker", false)] {
            if !setup {
                ctrl(&mut app, 'o');
            }
            for (bg, symbol) in cells(&app, 100, 34) {
                let surface = super::theme::surface();
                let accent = super::theme::accent();
                let accent2 = super::theme::accent2();
                assert!(
                    [want, surface, accent, accent2].contains(&bg),
                    "{label}: {symbol:?} has the terminal's own background"
                );
            }
            if !setup {
                press(&mut app, KeyCode::Esc);
            }
        }
    }
}

#[test]
fn the_run_screen_says_what_part_is_being_decoded() {
    let (mut app, _dir) = running_app();
    send(JobMessage::Event(Event::StageStarted {
        stage: Stage::Transcribe,
        message: "Transcribing...".into(),
    }));
    deliver(&mut app);
    let text = screen(&app, 100, 34);
    assert!(text.contains("decoding the first part"), "{text}");
    assert!(text.contains("Text appears here"), "{text}");

    send(JobMessage::Event(Event::Progress {
        stage: Stage::Transcribe,
        completed: 26.0,
        total: Some(64.0),
        unit: "s".into(),
    }));
    deliver(&mut app);
    let text = screen(&app, 100, 34);
    assert!(text.contains("decoding 00:26 to 00:52"), "{text}");
}
