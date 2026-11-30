//! A pop-up list for picking one option out of many (model, language, theme).

use ratatui::Frame;
use ratatui::crossterm::event::{KeyCode, KeyEvent};
use ratatui::layout::{Constraint, Flex, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Paragraph};

use super::theme::{self, Hit};

const PAGE: isize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    Model,
    Language,
    Theme,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ChoiceAction {
    None,
    /// The highlight moved (a theme is previewed as it does).
    Moved,
    Cancel,
    Choose(usize),
}

pub struct ChoiceList {
    pub kind: Choice,
    title: &'static str,
    items: Vec<String>,
    pub selected: usize,
    /// Where the highlight started, so Esc can go back to it.
    pub original: usize,
}

impl ChoiceList {
    pub fn new(kind: Choice, title: &'static str, items: Vec<String>, selected: usize) -> Self {
        let selected = selected.min(items.len().saturating_sub(1));
        ChoiceList {
            kind,
            title,
            items,
            selected,
            original: selected,
        }
    }

    fn go(&mut self, to: isize) -> ChoiceAction {
        let to = to.clamp(0, self.items.len() as isize - 1) as usize;
        if to == self.selected {
            ChoiceAction::None
        } else {
            self.selected = to;
            ChoiceAction::Moved
        }
    }

    /// Move the highlight by `delta` rows (the mouse wheel).
    pub fn step(&mut self, delta: isize) -> ChoiceAction {
        self.go(self.selected as isize + delta)
    }

    pub fn click(&mut self, index: usize) -> ChoiceAction {
        self.selected = index.min(self.items.len() - 1);
        ChoiceAction::Choose(self.selected)
    }

    pub fn handle_key(&mut self, key: &KeyEvent) -> ChoiceAction {
        let at = self.selected as isize;
        match key.code {
            KeyCode::Esc => ChoiceAction::Cancel,
            KeyCode::Enter => ChoiceAction::Choose(self.selected),
            KeyCode::Up => self.go(at - 1),
            KeyCode::Down => self.go(at + 1),
            KeyCode::PageUp => self.go(at - PAGE),
            KeyCode::PageDown => self.go(at + PAGE),
            KeyCode::Home => self.go(0),
            KeyCode::End => self.go(isize::MAX),
            _ => ChoiceAction::None,
        }
    }

    pub fn render(&self, frame: &mut Frame, area: Rect) {
        theme::add(area, Hit::ChoiceOutside);
        let widest = self
            .items
            .iter()
            .map(|i| i.chars().count())
            .max()
            .unwrap_or(0);
        let width = (widest as u16 + 6)
            .max(self.title.len() as u16 + 4)
            .max(36)
            .min(area.width);
        let [popup] = Layout::horizontal([Constraint::Length(width)])
            .flex(Flex::Center)
            .areas(area);
        let height = (self.items.len() as u16 + 2).min(area.height);
        let [popup] = Layout::vertical([Constraint::Length(height)])
            .flex(Flex::Center)
            .areas(popup);
        theme::clear(frame, popup);
        theme::add(popup, Hit::Nothing);
        let block = Block::bordered()
            .border_type(theme::BORDER)
            .border_style(Style::new().fg(theme::accent()))
            .title(Span::styled(
                format!(" {} ", self.title),
                Style::new()
                    .fg(theme::accent())
                    .add_modifier(Modifier::BOLD),
            ))
            .title_bottom(Span::styled(
                " ↑ ↓ move · Enter choose · Esc close ",
                theme::dim_style(),
            ));
        let inner = block.inner(popup);
        frame.render_widget(block, popup);

        let visible = inner.height as usize;
        let top = (self.selected + 1).saturating_sub(visible);
        for (row, index) in (top..self.items.len()).take(visible).enumerate() {
            let rect = Rect::new(inner.x, inner.y + row as u16, inner.width, 1);
            let style = if index == self.selected {
                Style::new()
                    .fg(theme::ink())
                    .bg(theme::accent())
                    .add_modifier(Modifier::BOLD)
            } else if theme::hovered(rect) {
                Style::new().fg(theme::accent2())
            } else {
                Style::new()
            };
            let marker = if index == self.original { "●" } else { " " };
            frame.render_widget(
                Paragraph::new(Line::from(Span::styled(
                    format!(" {marker} {}", self.items[index]),
                    style,
                ))),
                rect,
            );
            theme::add(rect, Hit::Choice(index));
        }
    }
}
