//! The first screen: choose a file, a model, a language and a device.

use std::path::PathBuf;

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::layout::{Constraint, Layout, Position, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};
use whispry_core::config::{
    DEFAULT_CHUNK_MINUTES, DEFAULT_MODEL, DeviceChoice, JobConfig, LANGUAGES, MODEL_REPOSITORIES,
    model_repository,
};
use whispry_core::models::parse_model_tags;

use super::choice::{Choice, ChoiceRow};
use super::input::TextInput;
use super::services::Services;
use super::theme::{self, Hit};

/// The big logo needs this many rows; shorter terminals get a one-line title.
const TALL: u16 = 28;

#[derive(Clone, Debug, PartialEq, Eq)]
enum ModelSelection {
    BuiltIn(usize),
    Downloaded(String),
    Custom,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    File,
    Model,
    /// The repository typed in when the model is "Custom".
    Custom,
    /// The user's tags for a downloaded or custom model.
    Tags,
    Language,
    Device,
    Advanced,
    Compute,
    Chunk,
    Start,
}

#[derive(Debug, PartialEq)]
pub enum SetupAction {
    None,
    Quit,
    /// Open the file browser.
    Browse,
    /// Open the full list for the Model or Language choice.
    Pick(Choice),
    Start(JobConfig),
}

const CUSTOM_LABEL: &str = "Custom (Hugging Face repo)";

const DEVICE_CHOICES: [DeviceChoice; 3] =
    [DeviceChoice::Auto, DeviceChoice::Cpu, DeviceChoice::Cuda];

/// One line of the device list.
struct DeviceRow {
    label: String,
    note: Option<String>,
    enabled: bool,
}

pub struct SetupState {
    pub file: TextInput,
    model: ModelSelection,
    pub custom: TextInput,
    tags: TextInput,
    /// 0 is auto-detect; the rest follow `LANGUAGES`.
    pub language: usize,
    pub device: usize,
    /// 0 is "best available"; the rest follow the device's compute types.
    pub compute: usize,
    pub chunk: TextInput,
    pub focus: Field,
    pub advanced_open: bool,
    pub errors: Vec<String>,
}

/// Remove the quotes a terminal adds when a file is dragged in, and expand `~`.
pub fn normalize_path(text: &str) -> PathBuf {
    let text = text.trim();
    let unquoted = ["\"", "'"]
        .iter()
        .find_map(|quote| text.strip_prefix(quote)?.strip_suffix(quote))
        .unwrap_or(text);
    if let Some(rest) = unquoted
        .strip_prefix("~/")
        .or_else(|| unquoted.strip_prefix("~\\"))
        && let Some(home) = std::env::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(unquoted)
}

fn cycle(index: usize, length: usize, forward: bool) -> usize {
    if forward {
        (index + 1) % length
    } else {
        (index + length - 1) % length
    }
}

fn capitalize(word: &str) -> String {
    let mut chars = word.chars();
    chars.next().map_or_else(String::new, |first| {
        first.to_uppercase().chain(chars).collect()
    })
}

impl SetupState {
    pub fn new(initial_file: Option<&std::path::Path>) -> Self {
        SetupState {
            file: TextInput::new(
                &initial_file.map_or_else(String::new, |p| p.display().to_string()),
            ),
            model: ModelSelection::BuiltIn(
                MODEL_REPOSITORIES
                    .iter()
                    .position(|(name, _)| *name == DEFAULT_MODEL)
                    .unwrap_or(0),
            ),
            custom: TextInput::new(""),
            tags: TextInput::new(""),
            language: 0,
            device: 0,
            compute: 0,
            chunk: TextInput::new(&DEFAULT_CHUNK_MINUTES.to_string()),
            focus: Field::File,
            advanced_open: false,
            errors: Vec::new(),
        }
    }

    fn is_custom(&self) -> bool {
        self.model == ModelSelection::Custom
    }

    fn is_downloaded(&self) -> bool {
        matches!(self.model, ModelSelection::Downloaded(_))
    }

    fn tag_target(&self) -> Option<String> {
        match &self.model {
            ModelSelection::Downloaded(repository) => Some(repository.clone()),
            ModelSelection::Custom => {
                let model = self.custom.text().trim();
                model_repository(model).map(str::to_string)
            }
            ModelSelection::BuiltIn(_) => None,
        }
    }

    fn load_tags(&mut self, services: &dyn Services) {
        let text = self
            .tag_target()
            .map(|model| services.model_tags(&model).join(", "))
            .unwrap_or_default();
        self.tags.set(&text);
    }

    fn persist_tags(&mut self, services: &dyn Services) {
        let Some(model) = self.tag_target() else {
            return;
        };
        let tags = parse_model_tags(self.tags.text());
        if let Err(error) = services.set_model_tags(&model, &tags) {
            self.errors = vec![format!("Could not save tags: {error}")];
        }
    }

    /// Every row in the model list: built-ins, downloaded custom models, Custom.
    fn model_rows(&self, services: &dyn Services) -> Vec<ModelSelection> {
        let mut rows: Vec<ModelSelection> = (0..MODEL_REPOSITORIES.len())
            .map(ModelSelection::BuiltIn)
            .collect();
        rows.extend(
            services
                .downloaded_custom_models()
                .into_iter()
                .map(ModelSelection::Downloaded),
        );
        rows.push(ModelSelection::Custom);
        rows
    }

    fn selected_model_index(&self, rows: &[ModelSelection]) -> usize {
        rows.iter()
            .position(|row| *row == self.model)
            .unwrap_or(rows.len().saturating_sub(1))
    }

    pub fn device_choice(&self) -> DeviceChoice {
        DEVICE_CHOICES[self.device]
    }

    fn fields(&self) -> Vec<Field> {
        let mut fields = vec![Field::File, Field::Model];
        if self.is_custom() {
            fields.push(Field::Custom);
            fields.push(Field::Tags);
        } else if self.is_downloaded() {
            fields.push(Field::Tags);
        }
        fields.extend([Field::Language, Field::Device, Field::Advanced]);
        if self.advanced_open {
            fields.extend([Field::Compute, Field::Chunk]);
        }
        fields.push(Field::Start);
        fields
    }

    fn move_focus(&mut self, forward: bool) {
        let fields = self.fields();
        let at = fields.iter().position(|f| *f == self.focus).unwrap_or(0);
        self.focus = fields[cycle(at, fields.len(), forward)];
    }

    fn sync_focus_tags(&mut self, services: &dyn Services) {
        if self.focus == Field::Tags {
            self.load_tags(services);
        }
    }

    fn device_rows(&self, services: &dyn Services) -> Vec<DeviceRow> {
        let system = services.system();
        let best = system
            .available_devices()
            .next()
            .map_or("CPU", |d| &d.label);
        let gpu = system.gpu();
        vec![
            DeviceRow {
                label: "Auto".into(),
                note: Some(format!("uses {best}")),
                enabled: true,
            },
            DeviceRow {
                label: "CPU".into(),
                note: None,
                enabled: true,
            },
            DeviceRow {
                label: gpu.label.clone(),
                note: gpu.reason.clone(),
                enabled: gpu.available,
            },
        ]
    }

    /// Compute types the chosen device offers, best first.
    fn compute_types(&self, services: &dyn Services) -> Vec<&'static str> {
        let system = services.system();
        let option = match self.device_choice() {
            DeviceChoice::Auto => system.available_devices().next(),
            DeviceChoice::Cpu => Some(system.device(whispry_core::platform::Device::Cpu)),
            DeviceChoice::Cuda => Some(system.gpu()).filter(|gpu| gpu.available),
        };
        option.map_or_else(Vec::new, |option| option.compute_types.clone())
    }

    fn change_device(&mut self, services: &dyn Services, forward: bool) {
        let rows = self.device_rows(services);
        let mut next = self.device;
        for _ in 0..rows.len() {
            next = cycle(next, rows.len(), forward);
            if rows[next].enabled {
                break;
            }
        }
        if next != self.device {
            self.device = next;
            self.compute = 0;
        }
    }

    /// Everything entered so far as a job, or what is wrong with it.
    pub fn build_config(&self, services: &dyn Services) -> Result<JobConfig, Vec<String>> {
        let mut problems = Vec::new();
        let mut config = JobConfig::new(normalize_path(self.file.text()));
        config.model = match &self.model {
            ModelSelection::BuiltIn(index) => MODEL_REPOSITORIES[*index].0.to_string(),
            ModelSelection::Downloaded(repository) => repository.clone(),
            ModelSelection::Custom => self.custom.text().trim().to_string(),
        };
        config.language = self
            .language
            .checked_sub(1)
            .map(|i| LANGUAGES[i].0.to_string());
        config.device = self.device_choice();
        config.compute_type = self
            .compute
            .checked_sub(1)
            .and_then(|i| self.compute_types(services).get(i).map(|t| t.to_string()));

        match self.chunk.text().trim().parse::<f64>() {
            Ok(minutes) => config.chunk_minutes = minutes,
            Err(_) => problems.push("Chunk length must be a number of minutes".to_string()),
        }
        if self.is_custom() && config.model.is_empty() {
            problems.push("Enter a Hugging Face repository, like owner/repo".to_string());
        }
        if self.file.text().trim().is_empty() {
            problems.push("Choose a file to transcribe".to_string());
        } else {
            problems.extend(services.validate(&config));
        }
        if problems.is_empty() {
            Ok(config)
        } else {
            Err(problems)
        }
    }

    fn start(&mut self, services: &dyn Services) -> SetupAction {
        match self.build_config(services) {
            Ok(config) => {
                self.errors.clear();
                SetupAction::Start(config)
            }
            Err(problems) => {
                self.errors = problems;
                SetupAction::None
            }
        }
    }

    /// Where the file browser should open: beside the current file, else at home.
    pub fn browse_start(&self) -> PathBuf {
        let current = normalize_path(self.file.text());
        let beside = if current.is_dir() {
            Some(current)
        } else {
            // A bare file name has an empty parent: that means "here".
            current.parent().map(|parent| {
                if parent.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    parent.to_path_buf()
                }
            })
        };
        beside
            .filter(|dir| dir.is_dir())
            .or_else(std::env::home_dir)
            .or_else(|| std::env::current_dir().ok())
            .unwrap_or_else(|| PathBuf::from("."))
    }

    pub fn choose_file(&mut self, path: &std::path::Path) {
        self.file.set(&path.display().to_string());
        self.errors.clear();
    }

    pub fn handle_paste(&mut self, text: &str, services: &dyn Services) {
        match self.focus {
            Field::File => self.file.insert(text),
            Field::Chunk => self.chunk.insert(text),
            Field::Custom => {
                self.custom.insert(text);
                self.load_tags(services);
            }
            Field::Tags => {
                self.tags.insert(text);
                self.persist_tags(services);
            }
            _ => {}
        }
    }

    pub fn handle_key(&mut self, key: &KeyEvent, services: &dyn Services) -> SetupAction {
        let control = key.modifiers.contains(KeyModifiers::CONTROL);
        if control && key.code == KeyCode::Enter {
            return self.start(services);
        }
        match key.code {
            KeyCode::Char('q' | 'c') if control => return SetupAction::Quit,
            KeyCode::Char('o') if control => return SetupAction::Browse,
            KeyCode::Char('s') if control => return self.start(services),
            KeyCode::Tab | KeyCode::Down => return self.focus_and_none(true, services),
            KeyCode::BackTab | KeyCode::Up => return self.focus_and_none(false, services),
            _ => {}
        }

        match self.focus {
            Field::File => {
                if key.code == KeyCode::Enter {
                    self.move_focus(true);
                    self.sync_focus_tags(services);
                } else {
                    self.file.handle_key(key);
                }
            }
            Field::Chunk => {
                if key.code == KeyCode::Enter {
                    self.move_focus(true);
                    self.sync_focus_tags(services);
                } else {
                    self.chunk.handle_key(key);
                }
            }
            Field::Custom => {
                if key.code == KeyCode::Enter {
                    self.move_focus(true);
                    self.sync_focus_tags(services);
                } else if self.custom.handle_key(key) {
                    self.load_tags(services);
                }
            }
            Field::Tags => {
                if key.code == KeyCode::Enter {
                    self.move_focus(true);
                } else if self.tags.handle_key(key) {
                    self.persist_tags(services);
                }
            }
            Field::Model if key.code == KeyCode::Enter => return SetupAction::Pick(Choice::Model),
            Field::Language if key.code == KeyCode::Enter => {
                return SetupAction::Pick(Choice::Language);
            }
            Field::Model | Field::Language | Field::Device | Field::Compute => {
                self.change_value(key.code, services)
            }
            Field::Advanced => {
                if matches!(key.code, KeyCode::Enter | KeyCode::Char(' ')) {
                    self.advanced_open = !self.advanced_open;
                }
            }
            Field::Start => {
                if key.code == KeyCode::Enter {
                    return self.start(services);
                }
            }
        }
        SetupAction::None
    }

    fn focus_and_none(&mut self, forward: bool, services: &dyn Services) -> SetupAction {
        self.move_focus(forward);
        self.sync_focus_tags(services);
        SetupAction::None
    }

    fn change_value(&mut self, code: KeyCode, services: &dyn Services) {
        let forward = match code {
            KeyCode::Right | KeyCode::Char(' ') => true,
            KeyCode::Left => false,
            KeyCode::Enter => {
                self.move_focus(true);
                self.sync_focus_tags(services);
                return;
            }
            _ => return,
        };
        match self.focus {
            Field::Model => {
                let rows = self.model_rows(services);
                let next = cycle(self.selected_model_index(&rows), rows.len(), forward);
                self.model = rows[next].clone();
                self.load_tags(services);
            }
            Field::Language => self.language = cycle(self.language, LANGUAGES.len() + 1, forward),
            Field::Device => self.change_device(services, forward),
            Field::Compute => {
                let options = self.compute_types(services).len() + 1;
                self.compute = cycle(self.compute, options, forward);
            }
            _ => {}
        }
    }

    // ----- mouse -----

    /// Give a clicked field focus.
    pub fn focus_on(&mut self, field: Field, services: &dyn Services) {
        if self.fields().contains(&field) {
            self.focus = field;
            self.sync_focus_tags(services);
        }
    }

    /// Choose a clicked device, if it can be used.
    pub fn pick_device(&mut self, index: usize, services: &dyn Services) {
        self.focus = Field::Device;
        if self
            .device_rows(services)
            .get(index)
            .is_some_and(|r| r.enabled)
            && index != self.device
        {
            self.device = index;
            self.compute = 0;
        }
    }

    // ----- drawing -----

    fn field_block(&self, field: Field, title: &str) -> Block<'static> {
        let focused = self.focus == field;
        let style = theme::focus_style(focused);
        let title = Span::styled(
            format!(" {title} "),
            if focused {
                style.add_modifier(Modifier::BOLD)
            } else {
                style
            },
        );
        Block::bordered()
            .border_type(theme::BORDER)
            .border_style(style)
            .title(title)
    }

    /// A boxed choice with a ◀ and ▶ you can press.
    fn render_select(
        &self,
        frame: &mut Frame,
        area: Rect,
        field: Field,
        title: &str,
        text: String,
    ) {
        let block = self.field_block(field, title);
        let inner = block.inner(area);
        frame.render_widget(block, area);
        theme::add(area, Hit::Setup(field));
        let arrow = Style::new().fg(if self.focus == field {
            theme::accent()
        } else {
            theme::dim()
        });
        let hot = |rect: Rect| {
            if theme::hovered(rect) {
                Style::new()
                    .fg(theme::accent2())
                    .add_modifier(Modifier::BOLD)
            } else {
                arrow
            }
        };
        let left = Rect::new(inner.x, inner.y, 3.min(inner.width), 1);
        let right = Rect::new(
            inner.right().saturating_sub(3),
            inner.y,
            3.min(inner.width),
            1,
        );
        frame.render_widget(
            Paragraph::new(Span::styled("◀", hot(left))),
            Rect::new(left.x + 1, left.y, 1, 1),
        );
        frame.render_widget(
            Paragraph::new(Span::styled("▶", hot(right))),
            Rect::new(right.x + 1, right.y, 1, 1),
        );
        theme::add(left, Hit::Arrow(field, false));
        theme::add(right, Hit::Arrow(field, true));
        let mid = Rect::new(inner.x + 3, inner.y, inner.width.saturating_sub(6), 1);
        let style = if self.focus == field {
            Style::new().add_modifier(Modifier::BOLD)
        } else {
            Style::new()
        };
        frame.render_widget(Paragraph::new(Span::styled(text, style)), mid);
    }

    fn model_label(name: &str, services: &dyn Services) -> String {
        let state = if services.is_model_downloaded(name) {
            "downloaded"
        } else {
            "downloads on first use"
        };
        format!("{} ({state})", capitalize(name))
    }

    fn model_row_label(row: &ModelSelection, services: &dyn Services) -> String {
        match row {
            ModelSelection::BuiltIn(index) => {
                Self::model_label(MODEL_REPOSITORIES[*index].0, services)
            }
            ModelSelection::Downloaded(repository) => {
                let mut label = format!("{repository} (downloaded)");
                let tags = services.model_tags(repository);
                if !tags.is_empty() {
                    label.push_str(&format!(" [{}]", tags.join(", ")));
                }
                label
            }
            ModelSelection::Custom => CUSTOM_LABEL.to_string(),
        }
    }

    fn model_text(&self, services: &dyn Services) -> String {
        Self::model_row_label(&self.model, services)
    }

    /// The title, rows and current item of the full list for a choice.
    pub fn choices(
        &self,
        kind: Choice,
        services: &dyn Services,
    ) -> Option<(&'static str, Vec<ChoiceRow>, usize)> {
        match kind {
            Choice::Model => {
                let model_rows = self.model_rows(services);
                let selected = self.selected_model_index(&model_rows);
                let mut rows = vec![ChoiceRow::heading("Built-in")];
                let mut in_downloaded = false;
                for row in &model_rows {
                    match row {
                        ModelSelection::BuiltIn(_) => {
                            rows.push(ChoiceRow::item(Self::model_row_label(row, services)));
                        }
                        ModelSelection::Downloaded(_) => {
                            if !in_downloaded {
                                rows.push(ChoiceRow::heading("Downloaded custom"));
                                in_downloaded = true;
                            }
                            rows.push(ChoiceRow::item(Self::model_row_label(row, services)));
                        }
                        ModelSelection::Custom => {
                            rows.push(ChoiceRow::heading("Custom"));
                            rows.push(ChoiceRow::item(CUSTOM_LABEL));
                        }
                    }
                }
                Some(("Model", rows, selected))
            }
            Choice::Language => {
                let mut rows = vec![ChoiceRow::item("Auto-detect")];
                rows.extend(
                    LANGUAGES
                        .iter()
                        .map(|(code, name)| ChoiceRow::item(format!("{name} ({code})"))),
                );
                Some(("Language", rows, self.language))
            }
            Choice::Theme => None,
        }
    }

    /// Apply a row picked from the full list.
    pub fn set_choice(&mut self, kind: Choice, index: usize, services: &dyn Services) {
        match kind {
            Choice::Model => {
                if let Some(row) = self.model_rows(services).get(index) {
                    self.model = row.clone();
                }
                if self.is_custom() {
                    self.focus = Field::Custom;
                }
                self.load_tags(services);
            }
            Choice::Language => self.language = index,
            Choice::Theme => {}
        }
    }

    fn language_text(&self) -> String {
        match self.language.checked_sub(1) {
            None => "Auto-detect".to_string(),
            Some(i) => format!("{} ({})", LANGUAGES[i].1, LANGUAGES[i].0),
        }
    }

    fn compute_text(&self, services: &dyn Services) -> String {
        match self.compute.checked_sub(1) {
            None => "Best available".to_string(),
            Some(i) => self
                .compute_types(services)
                .get(i)
                .map_or("Best available", |t| t)
                .to_string(),
        }
    }

    // The arguments are all distinct, per-field display details.
    #[allow(clippy::too_many_arguments)]
    fn render_text_field(
        &self,
        frame: &mut Frame,
        area: Rect,
        field: Field,
        title: &str,
        input: &TextInput,
        hint: &str,
        placeholder: &str,
    ) {
        let block = self.field_block(field, title);
        let inner = block.inner(area);
        frame.render_widget(block, area);
        theme::add(area, Hit::Setup(field));
        let hint_width = hint.chars().count() as u16;
        let room = (inner.width.saturating_sub(hint_width + 1)) as usize;
        let (shown, cursor) = input.window(room);
        let mut spans = vec![Span::raw(shown)];
        if input.text().is_empty() && self.focus != field {
            spans = vec![Span::styled(placeholder.to_string(), theme::dim_style())];
        }
        frame.render_widget(Paragraph::new(Line::from(spans)), inner);
        if !hint.is_empty() {
            let x = inner.right().saturating_sub(hint_width);
            let hint_area = Rect::new(x, inner.y, hint_width.min(inner.width), 1);
            let style = if theme::hovered(hint_area) {
                Style::new()
                    .fg(theme::accent2())
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::new().fg(theme::accent())
            };
            frame.render_widget(
                Paragraph::new(Span::styled(hint.to_string(), style)),
                hint_area,
            );
            theme::add(hint_area, Hit::Browse);
        }
        if self.focus == field {
            frame.set_cursor_position(Position::new(inner.x + cursor as u16, inner.y));
        }
    }

    fn render_tags_field(&self, frame: &mut Frame, area: Rect) {
        self.render_text_field(
            frame,
            area,
            Field::Tags,
            "Model tags (comma-separated)",
            &self.tags,
            "",
            "e.g. English, offline",
        );
    }

    pub fn render(&self, frame: &mut Frame, area: Rect, services: &dyn Services) {
        let width = area.width.min(90);
        let area = Rect::new(
            area.x + (area.width - width) / 2,
            area.y,
            width,
            area.height,
        );
        let advanced_height = if self.advanced_open { 4 } else { 1 };
        let error_height = if self.errors.is_empty() {
            0
        } else {
            self.errors.len() as u16 + 2
        };
        let extra_height = if self.is_custom() {
            6
        } else if self.is_downloaded() {
            3
        } else {
            0
        };
        let [
            header,
            file,
            pickers,
            extra,
            device,
            advanced,
            start,
            errors,
            footer,
        ] = Layout::vertical([
            Constraint::Length(if area.height >= TALL { 5 } else { 3 }),
            Constraint::Length(3),
            Constraint::Length(3),
            Constraint::Length(extra_height),
            Constraint::Length(5),
            Constraint::Length(advanced_height),
            Constraint::Length(3),
            Constraint::Length(error_height),
            Constraint::Min(1),
        ])
        .areas(area);

        self.render_header(frame, header, services);
        self.render_text_field(
            frame,
            file,
            Field::File,
            "File",
            &self.file,
            "Ctrl+O browse",
            "(none)",
        );

        let [model_area, language_area] =
            Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                .areas(pickers);
        for (area, field, title, text) in [
            (model_area, Field::Model, "Model", self.model_text(services)),
            (
                language_area,
                Field::Language,
                "Language",
                self.language_text(),
            ),
        ] {
            self.render_select(frame, area, field, title, text);
        }

        if self.is_custom() {
            let [custom_area, tags_area] =
                Layout::vertical([Constraint::Length(3), Constraint::Length(3)]).areas(extra);
            self.render_text_field(
                frame,
                custom_area,
                Field::Custom,
                "Hugging Face repository (Whisper model)",
                &self.custom,
                "",
                "owner/name, e.g. Systran/faster-whisper-small",
            );
            self.render_tags_field(frame, tags_area);
        } else if self.is_downloaded() {
            self.render_tags_field(frame, extra);
        }
        self.render_devices(frame, device, services);
        self.render_advanced(frame, advanced, services);

        let focused = self.focus == Field::Start;
        let width = 30.min(start.width);
        let button = Rect::new(start.x + (start.width - width) / 2, start.y, width, 3);
        let hot = focused || theme::hovered(button);
        let color = if hot {
            theme::accent2()
        } else {
            theme::accent()
        };
        let mut style = Style::new().fg(color).add_modifier(Modifier::BOLD);
        if focused {
            style = style.fg(theme::ink()).bg(theme::accent());
        } else if hot {
            style = style.fg(theme::ink()).bg(theme::accent2());
        }
        frame.render_widget(
            Paragraph::new("▶  Start transcription")
                .centered()
                .style(style)
                .block(
                    Block::bordered()
                        .border_type(theme::BORDER)
                        .border_style(Style::new().fg(color).bg(style.bg.unwrap_or(theme::bg()))),
                ),
            button,
        );
        theme::add(button, Hit::Setup(Field::Start));

        if !self.errors.is_empty() {
            let lines: Vec<Line> = self
                .errors
                .iter()
                .map(|e| Line::from(format!("• {e}")))
                .collect();
            frame.render_widget(
                Paragraph::new(lines)
                    .style(Style::new().fg(theme::error()))
                    .block(
                        Block::bordered()
                            .border_type(theme::BORDER)
                            .border_style(Style::new().fg(theme::error()))
                            .title(" Please fix "),
                    ),
                errors,
            );
        }

        let hints = " Tab move · ←/→ change · Ctrl+S / Ctrl+Enter start · Ctrl+Q quit";
        frame.render_widget(
            Paragraph::new(Span::styled(hints, theme::dim_style())),
            footer,
        );
        theme::chips(frame, Rect::new(footer.x, footer.y, footer.width, 1));
    }

    fn render_header(&self, frame: &mut Frame, area: Rect, services: &dyn Services) {
        let system = services.system();
        let gpu = if system.gpu().available {
            "GPU ready"
        } else {
            "no GPU"
        };
        let info = Line::from(Span::styled(
            format!(
                "{} · {} CPU threads · {gpu}",
                system.os_label, system.cpu_threads
            ),
            theme::dim_style(),
        ));
        let tagline = "private, local speech-to-text";
        if area.height >= 5 && area.width >= theme::LOGO_WIDTH {
            let [logo_area, info_area] =
                Layout::vertical([Constraint::Length(3), Constraint::Length(2)]).areas(area);
            frame.render_widget(Paragraph::new(theme::logo()), logo_area);
            frame.render_widget(
                Paragraph::new(vec![Line::from(format!("Whispry · {tagline}")), info]),
                info_area,
            );
        } else {
            let mut title = theme::gradient_text("Whispry");
            title.push(Span::raw(format!("  {tagline}")));
            frame.render_widget(Paragraph::new(vec![Line::from(title), info]), area);
        }
    }

    fn render_devices(&self, frame: &mut Frame, area: Rect, services: &dyn Services) {
        let block = self.field_block(Field::Device, "Device");
        let inner = block.inner(area);
        frame.render_widget(block, area);
        for (index, row) in self.device_rows(services).into_iter().enumerate() {
            let y = inner.y + index as u16;
            if y >= inner.bottom() {
                break;
            }
            let rect = Rect::new(inner.x, y, inner.width, 1);
            let selected = index == self.device;
            let marker = if selected { "◉" } else { "○" };
            let mut style = if !row.enabled {
                theme::dim_style()
            } else if selected {
                Style::new().fg(theme::ok()).add_modifier(Modifier::BOLD)
            } else if theme::hovered(rect) {
                Style::new().fg(theme::accent2())
            } else {
                Style::new()
            };
            if !row.enabled {
                style = style.add_modifier(Modifier::DIM);
            }
            let mut spans = vec![Span::styled(format!("{marker} {}", row.label), style)];
            if let Some(note) = row.note {
                spans.push(Span::styled(format!("  {note}"), theme::dim_style()));
            }
            frame.render_widget(Paragraph::new(Line::from(spans)), rect);
            if row.enabled {
                theme::add(rect, Hit::Device(index));
            }
        }
    }

    fn render_advanced(&self, frame: &mut Frame, area: Rect, services: &dyn Services) {
        let focused = self.focus == Field::Advanced;
        let header = Rect::new(area.x, area.y, area.width, 1);
        let style = if focused || theme::hovered(header) {
            Style::new()
                .fg(theme::accent())
                .add_modifier(Modifier::BOLD)
        } else {
            theme::dim_style()
        };
        let marker = if self.advanced_open { "▾" } else { "▸" };
        frame.render_widget(
            Paragraph::new(Span::styled(format!("{marker} Advanced"), style)),
            header,
        );
        theme::add(header, Hit::Setup(Field::Advanced));
        if !self.advanced_open {
            return;
        }
        let rest = Rect::new(area.x, area.y + 1, area.width, area.height - 1);
        let [compute, chunk] =
            Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)])
                .areas(rest);
        self.render_select(
            frame,
            compute,
            Field::Compute,
            "Compute type",
            self.compute_text(services),
        );
        self.render_text_field(
            frame,
            chunk,
            Field::Chunk,
            "Minutes per chunk",
            &self.chunk,
            "",
            "(none)",
        );
    }
}
