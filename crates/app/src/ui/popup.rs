use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use handcraft_core::action::{Action, ActionError, AssistRequest};
use handcraft_core::assist::{AssistEvent, AssistRequestId, AssistService};
use handcraft_core::autofix::{AppRules, Refusal};
use handcraft_core::bridge::{BridgeError, ReplaceOutcome};
use handcraft_core::cache::{CacheStore, SqliteCacheStore};
use handcraft_core::constant::{AUTO_FIX_ON_OPEN, LLM_MAX_INPUT_CHARS, MAX_SUGGESTIONS};
use handcraft_core::inference::{EngineStatus, RuntimeParams};
use handcraft_core::text::UserText;
use slint::{ComponentHandle, ModelRc, PhysicalPosition, SharedString, VecModel, Weak};
use tokio::sync::mpsc;

use crate::bootstrap::state::{ActivePopupSession, AppState};
use crate::ui::{pill, underline};
use crate::{PopupSuggestion, PopupWindow};

/// Delay before warming the cache index on `--tray` startup.
const INDEX_WARM_DELAY: Duration = Duration::from_secs(15);

/// Gap in physical pixels between the text anchor and the popup window.
pub const POPUP_ANCHOR_GAP_PX: i32 = 8;

/// Scales a logical popup size to physical pixels for the given DPI factor.
pub fn scale_popup_size(logical: Size, scale: f32) -> Size {
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    Size {
        width: ((logical.width as f32 * scale).round() as i32).max(1),
        height: ((logical.height as f32 * scale).round() as i32).max(1),
    }
}

/// Physical popup size for `logical`, using the live popup window's scale
/// factor (falls back to 1.0 when the window is gone).
fn physical_popup_size(popup_weak: &Weak<PopupWindow>, logical: Size) -> Size {
    let scale = popup_weak
        .upgrade()
        .map(|win| win.window().scale_factor())
        .unwrap_or(1.0);
    scale_popup_size(logical, scale)
}

/// 2D point in physical screen pixels (may be negative on secondary monitors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Point {
    pub x: i32,
    pub y: i32,
}

/// 2D size in physical screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub width: i32,
    pub height: i32,
}

/// Monitor work area rectangle in physical screen pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

/// Computes the top-left position of the popup window in physical pixels.
///
/// Places the popup `POPUP_ANCHOR_GAP_PX` below `anchor`, flipping above `anchor`
/// when there is not enough room below, and clamps the result to `work_area`
/// (including negative coordinates on secondary monitors).
pub fn place_popup(anchor: Point, popup_size: Size, work_area: Rect) -> Point {
    let work_right = work_area.x.saturating_add(work_area.width);
    let work_bottom = work_area.y.saturating_add(work_area.height);

    let max_x = work_right.saturating_sub(popup_size.width).max(work_area.x);
    let max_y = work_bottom
        .saturating_sub(popup_size.height)
        .max(work_area.y);

    let below_y = anchor.y.saturating_add(POPUP_ANCHOR_GAP_PX);
    let fits_below = below_y.saturating_add(popup_size.height) <= work_bottom;

    let raw_y = if fits_below {
        below_y
    } else {
        anchor
            .y
            .saturating_sub(POPUP_ANCHOR_GAP_PX)
            .saturating_sub(popup_size.height)
    };

    Point {
        x: anchor.x.clamp(work_area.x, max_x),
        y: raw_y.clamp(work_area.y, max_y),
    }
}

/// High-level state of the popup window, matching `popup.slint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PopupStatus {
    Working,
    LoadingModel,
    Done,
    NotEnglish,
    Error,
    NoModel,
}

impl PopupStatus {
    /// Returns the Slint string identifier for this popup state.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Working => "working",
            Self::LoadingModel => "loading-model",
            Self::Done => "done",
            Self::NotEnglish => "not-english",
            Self::Error => "error",
            Self::NoModel => "no-model",
        }
    }
}

/// Status of an individual suggestion card in the popup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CardStatus {
    Streaming,
    Ready,
    /// Reserved: the Slint card already renders this state, but no code path sets it yet.
    #[allow(dead_code)]
    Retrying,
    Truncated,
    Empty,
}

/// Status text shown when typing an instruction cancels a running stream.
pub const CANCELLED_STATUS_TEXT: &str = "Cancelled — press Enter to generate";

impl CardStatus {
    /// `true` only for finished cards whose text may be applied.
    ///
    /// `Truncated` cards are usable only because the UI labels them
    /// "Cut off" — an explicit warning that the result was incomplete.
    /// `Streaming` and `Retrying` cards hold partial text and must never
    /// be applied, even if a stale button activation races the stream.
    pub fn is_usable(self) -> bool {
        matches!(self, Self::Ready | Self::Truncated)
    }

    /// Returns the Slint string identifier for this card status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Streaming => "streaming",
            Self::Ready => "ready",
            Self::Retrying => "retrying",
            Self::Truncated => "truncated",
            Self::Empty => "empty",
        }
    }
}

/// Data for a single suggestion card in the popup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupCard {
    pub text: String,
    pub status: CardStatus,
}

impl PopupCard {
    /// Converts this card into a Slint `PopupSuggestion` struct.
    pub fn to_slint(&self) -> PopupSuggestion {
        PopupSuggestion {
            text: SharedString::from(self.text.as_str()),
            status: SharedString::from(self.status.as_str()),
        }
    }
}

/// `true` when `card` holds a finished, non-empty result that may be applied.
///
/// This is the Rust mirror of the Slint `button-enabled` gate on suggestion
/// cards; the handler checks it again so a partial stream can never be
/// applied even if a click races the UI update.
pub fn card_is_usable(card: &PopupCard) -> bool {
    card.status.is_usable() && !card.text.trim().is_empty()
}

/// Initial popup status for a hotkey run.
///
/// A cold start with a local model that is not loaded yet shows
/// `LoadingModel` ("Loading model…") instead of the bare working spinner;
/// the caller transitions it to `Working` once the load task finishes.
pub fn initial_popup_status(
    ready: bool,
    has_local_model: bool,
    engine_ready: bool,
    over_llm_limit: bool,
) -> PopupStatus {
    if !ready {
        PopupStatus::NoModel
    } else if over_llm_limit {
        PopupStatus::Done
    } else if has_local_model && !engine_ready {
        PopupStatus::LoadingModel
    } else {
        PopupStatus::Working
    }
}

/// Refusal message when the captured process is on the auto-mode `NEVER`
/// blocklist (terminals, password managers, Handcraft itself).
///
/// Reuses [`AppRules::check`] with `cloud = false` so only the
/// `Unsupported` refusal (the `NEVER` list) blocks the manual popup;
/// user-paused apps and API allow-lists are auto-mode concerns and do not
/// block an explicit hotkey press. An empty name means the process lookup
/// failed (the caller maps `None` to `""`), which is fail-closed but is
/// not a blocklist hit, so it gets honest "could not verify" copy.
pub fn popup_blocklist_refusal(rules: &AppRules, process_name: &str) -> Option<&'static str> {
    if process_name.trim().is_empty() {
        return Some("Could not verify the active app; popup unavailable.");
    }
    match rules.check(process_name, false) {
        Err(Refusal::Unsupported) => Some("Terminals and password managers aren't supported."),
        _ => None,
    }
}

/// Lower-case executable name for `pid`, Windows only.
///
/// Non-Windows builds have no process-name lookup in the app crate, so the
/// blocklist check is skipped there (the app is Windows-only in practice).
#[cfg(target_os = "windows")]
fn process_name_for_pid(pid: u32) -> Option<String> {
    handcraft_os::windows::activity::process_name(pid)
}

#[cfg(not(target_os = "windows"))]
fn process_name_for_pid(_pid: u32) -> Option<String> {
    None
}

/// View model pushed to `PopupWindow` from the UI controller.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopupState {
    pub status: PopupStatus,
    pub input_preview: String,
    pub quick_fix: Option<String>,
    pub quick_fix_checked: bool,
    pub read_only_target: bool,
    pub cards: Vec<PopupCard>,
    pub model_name: String,
    pub status_text: String,
    pub error_message: String,
    pub error_retryable: bool,
    pub error_show_setup: bool,
    pub show_more_button: bool,
    pub more_enabled: bool,
}

impl Default for PopupState {
    fn default() -> Self {
        Self {
            status: PopupStatus::Working,
            input_preview: String::new(),
            quick_fix: None,
            quick_fix_checked: false,
            read_only_target: false,
            cards: Vec::new(),
            model_name: String::new(),
            status_text: String::new(),
            error_message: String::new(),
            error_retryable: false,
            error_show_setup: false,
            show_more_button: false,
            more_enabled: false,
        }
    }
}

impl PopupState {
    /// Updates `show_more_button` and `more_enabled` from the current status and card count.
    pub fn sync_more_button(&mut self, over_llm_limit: bool) {
        let count = self.cards.len();
        let can_show = !over_llm_limit
            && count < MAX_SUGGESTIONS
            && matches!(self.status, PopupStatus::Working | PopupStatus::Done);
        self.show_more_button = can_show;
        self.more_enabled = can_show && self.status == PopupStatus::Done;
    }
}

/// Formats selected text into a single-line preview capped at `max_chars`.
pub fn single_line_preview(text: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut prev_space = false;
    let mut count = 0;

    for ch in text.trim().chars() {
        let normalized = if ch.is_whitespace() { ' ' } else { ch };
        if normalized == ' ' && prev_space {
            continue;
        }
        if count >= max_chars {
            out.push('…');
            break;
        }
        out.push(normalized);
        prev_space = normalized == ' ';
        count += 1;
    }

    out
}

/// Pushes `state` onto a live `PopupWindow`.
pub fn apply_popup_state(window: &PopupWindow, state: &PopupState) {
    window.set_popup_state(SharedString::from(state.status.as_str()));
    window.set_input_preview(SharedString::from(state.input_preview.as_str()));

    match &state.quick_fix {
        Some(text) => {
            window.set_has_quick_fix(true);
            window.set_quick_fix_text(SharedString::from(text.as_str()));
        }
        None => {
            window.set_has_quick_fix(false);
            window.set_quick_fix_text(SharedString::default());
        }
    }
    window.set_quick_fix_checked(state.quick_fix_checked);

    window.set_read_only_target(state.read_only_target);
    let slint_cards: Vec<PopupSuggestion> = state.cards.iter().map(PopupCard::to_slint).collect();
    let count = i32::try_from(slint_cards.len()).unwrap_or(i32::MAX);
    let model: ModelRc<PopupSuggestion> = Rc::new(VecModel::from(slint_cards)).into();
    window.set_suggestions(model);
    window.set_suggestion_count(count);

    window.set_model_name(SharedString::from(state.model_name.as_str()));
    window.set_status_text(SharedString::from(state.status_text.as_str()));
    window.set_error_message(SharedString::from(state.error_message.as_str()));
    window.set_error_retryable(state.error_retryable);
    window.set_error_show_setup(state.error_show_setup);
    window.set_show_more_button(state.show_more_button);
    window.set_more_enabled(state.more_enabled);
    window.set_reduced_motion(handcraft_os::shell::prefers_reduced_motion());
}

/// Warms the SQLite cache index on startup (with a 15 s delay when `--tray` is used).
pub async fn handle_warm_startup(state: Arc<AppState>, start_in_tray: bool) {
    if start_in_tray {
        tokio::time::sleep(INDEX_WARM_DELAY).await;
    }

    let db = Arc::clone(&state.db);
    let _ = tokio::task::spawn_blocking(move || {
        #[cfg(windows)]
        let _guard = handcraft_os::windows::BackgroundPriorityGuard::enter();

        let store = SqliteCacheStore::new(db);
        match store.warm_index() {
            Ok(count) => tracing::info!(entries = count, "cache index warmed"),
            Err(err) => tracing::warn!(error = %err, "cache index warm-up failed"),
        }
    })
    .await;
}

/// Handles a global hotkey press: cancels active work, captures text + loads model in parallel,
/// opens the popup near the anchor, and starts auto-Fix.
pub async fn handle_hotkey_pressed(state: Arc<AppState>, popup_weak: Weak<PopupWindow>) {
    let trigger_start = Instant::now();
    // Claim a new generation: any older run still awaiting capture or a
    // model load must discard its completion instead of overwriting this
    // run's session/display.
    let generation = state.next_popup_generation();

    // Cancel any previous assist request and hide the popup immediately.
    cancel_active_request(&state);
    hide_popup(&popup_weak);

    let bridge = Arc::clone(&state.bridge);
    let capture_task = tokio::task::spawn_blocking(move || bridge.capture());

    let model_cfg = state.active_model_config();
    let engine = Arc::clone(&state.engine);
    let prefix_dir = state.data_dir.join("prefixes");
    let load_task = tokio::spawn(async move {
        if let Some(cfg) = model_cfg {
            let params = RuntimeParams {
                prefix_dir,
                ..RuntimeParams::default()
            };
            Some(engine.ensure_loaded(&cfg, params).await)
        } else {
            None
        }
    });

    let capture_res = match capture_task.await {
        Ok(res) => res,
        Err(err) => {
            tracing::error!(error = %err, "capture task panicked");
            if state.popup_generation_is_current(generation) {
                let anchor = caret_anchor_fallback(&state).await;
                show_error_popup(
                    &popup_weak,
                    "Text capture failed unexpectedly.",
                    anchor,
                    true,
                    false,
                );
            }
            return;
        }
    };
    if !state.popup_generation_is_current(generation) {
        return;
    }

    let captured = match capture_res {
        Ok(captured) => captured,
        Err(err) => {
            if matches!(err, BridgeError::PasswordField) {
                tracing::info!(password_field = true, "refused password field capture");
            } else {
                tracing::info!(error = %err, "capture rejected");
            }
            let msg = bridge_error_message(&err);
            let anchor = caret_anchor_fallback(&state).await;
            // Password fields will refuse again on retry; other capture
            // failures (no selection, transient UIA) are worth retrying.
            show_error_popup(
                &popup_weak,
                msg,
                anchor,
                !matches!(err, BridgeError::PasswordField),
                false,
            );
            return;
        }
    };

    let anchor = captured.anchor.map(|r| Point {
        x: r.x,
        y: r.y.saturating_add(r.height),
    });

    // NEVER blocklist (terminals, password managers, Handcraft itself):
    // the bridge only rejects known terminal window classes, so consult
    // the same AppRules the auto-mode path uses, keyed by the captured
    // process. Refuse before any assist request or display.
    #[cfg(target_os = "windows")]
    {
        let process_name = process_name_for_pid(captured.target.process_id).unwrap_or_default();
        if let Some(msg) = popup_blocklist_refusal(&state.prefs_now().rules, &process_name) {
            tracing::info!(process_name = %process_name, "popup capture refused by blocklist");
            show_error_popup(&popup_weak, msg, anchor, false, false);
            return;
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = process_name_for_pid(captured.target.process_id);

    let anchor = anchor.unwrap_or(Point { x: 200, y: 200 });
    let work_area = work_area_for_point(anchor);
    let pos = place_popup(
        anchor,
        physical_popup_size(
            &popup_weak,
            Size {
                width: 440,
                height: 340,
            },
        ),
        work_area,
    );

    let preview = single_line_preview(captured.text.expose(), 72);
    let read_only = captured.read_only;
    let model_name = state
        .active_model_config()
        .map(|c| c.id)
        .unwrap_or_default();

    let over_llm_limit = captured.text.expose().chars().count() > LLM_MAX_INPUT_CHARS;
    let engine_ready = matches!(state.engine.status(), EngineStatus::Ready { .. });
    let mut view = PopupState {
        status: initial_popup_status(
            state.readiness().is_ready(),
            state.active_model_config().is_some(),
            engine_ready,
            over_llm_limit,
        ),
        input_preview: preview,
        read_only_target: read_only,
        model_name,
        ..PopupState::default()
    };

    // Only the over-limit `Done` state carries this guidance: when no
    // engine is ready, `NoModel` ("Pick a model…") wins and the text
    // would contradict that card.
    if over_llm_limit && view.status == PopupStatus::Done {
        view.status_text =
            format!("Select up to {LLM_MAX_INPUT_CHARS} characters for AI suggestions");
    }
    view.sync_more_button(over_llm_limit);

    let prefs_popup = state.prefs_now();
    let loading_style = i32::from(prefs_popup.loading_style);
    let loading_opacity = f32::from(prefs_popup.loading_opacity) / 100.0;
    let weak_style = popup_weak.clone();
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(win) = weak_style.upgrade() {
            win.set_loading_style(loading_style);
            win.set_loading_opacity(loading_opacity);
        }
    });

    let request = AssistRequest {
        action: Action::Fix,
        text: captured.text.clone(),
        instruction: None,
        primary_only: state.readiness().is_cloud(),
        // The language gate applies to every engine: cloud models must
        // not receive non-English text (Hinglish, Devanagari, ...).
        skip_language_gate: false,
    };

    if !state.popup_generation_is_current(generation) {
        return;
    }
    {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        *guard = Some(ActivePopupSession {
            captured,
            quick_fix: None,
            quick_fix_checked: false,
            suggestions: Vec::new(),
            last_request: request.clone(),
            view: view.clone(),
            request_id: None,
        });
    }

    show_popup_at(&popup_weak, &view, pos, true);
    tracing::info!(
        trigger_to_popup_ms =
            u64::try_from(trigger_start.elapsed().as_millis()).unwrap_or(u64::MAX),
        "popup_shown"
    );

    if !AUTO_FIX_ON_OPEN || over_llm_limit {
        // No assist will run in this branch, so a load failure is not
        // surfaced; only leave the loading state if it was shown.
        let _ = load_task.await;
        if state.popup_generation_is_current(generation) && view.status == PopupStatus::LoadingModel
        {
            view.status = PopupStatus::Working;
            push_popup_state(&popup_weak, &view);
        }
        return;
    }

    let load_result = load_task.await;
    // A newer hotkey press superseded this run while the model loaded.
    if !state.popup_generation_is_current(generation) {
        return;
    }
    if let Ok(Some(Err(err))) = load_result {
        tracing::warn!(error = %err, "model load failed during hotkey");
        view.status = PopupStatus::Error;
        view.error_message = err.to_string();
        view.error_retryable = true;
        view.error_show_setup = true;
        view.sync_more_button(over_llm_limit);
        push_popup_state(&popup_weak, &view);
        return;
    }
    if view.status == PopupStatus::LoadingModel {
        // Load finished: leave the loading-model state for the stream.
        view.status = PopupStatus::Working;
        if let Ok(mut guard) = state.popup_session.lock()
            && let Some(session) = guard.as_mut()
        {
            session.view = view.clone();
        }
        push_popup_state(&popup_weak, &view);
    }

    let (tx, rx) = mpsc::channel::<AssistEvent>(64);
    let req_id = state.assist.start(request, tx);
    {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(session) = guard.as_mut() {
            session.request_id = Some(req_id);
        }
    }

    stream_assist_events(
        state,
        popup_weak,
        req_id,
        rx,
        view,
        over_llm_limit,
        false,
        trigger_start,
        generation,
    )
    .await;
}

/// Cancels any active assist request without hiding the popup (e.g. when typing an instruction).
pub async fn handle_cancel_assist(state: Arc<AppState>, popup_weak: Weak<PopupWindow>) {
    if !cancel_active_request(&state) {
        return;
    }

    let updated_view = {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(session) = guard.as_mut() {
            if matches!(
                session.view.status,
                PopupStatus::Working | PopupStatus::LoadingModel
            ) {
                session.view.status = PopupStatus::Done;
                // Visible feedback instead of a silent flip to Done:
                // the user typed, which cancelled the stream.
                session.view.status_text = CANCELLED_STATUS_TEXT.to_string();
                // Drop partial streamed text so it is neither shown as a
                // finished result nor applicable.
                for card in &mut session.view.cards {
                    if card.status == CardStatus::Streaming {
                        card.text.clear();
                        card.status = CardStatus::Empty;
                    }
                }
            }
            let over_llm_limit =
                session.captured.text.expose().chars().count() > LLM_MAX_INPUT_CHARS;
            session.view.sync_more_button(over_llm_limit);
            Some(session.view.clone())
        } else {
            None
        }
    };

    if let Some(view) = updated_view {
        push_popup_state(&popup_weak, &view);
    }
}

/// Runs `Action::Rewrite` using the user-supplied instruction on the captured popup text.
pub async fn handle_submit_instruction(
    state: Arc<AppState>,
    popup_weak: Weak<PopupWindow>,
    instruction: String,
) {
    start_followup_assist(state, popup_weak, Action::Rewrite, Some(instruction)).await;
}

/// Runs `Action::ImprovePrompt` on the captured popup text.
pub async fn handle_improve_prompt(state: Arc<AppState>, popup_weak: Weak<PopupWindow>) {
    start_followup_assist(state, popup_weak, Action::ImprovePrompt, None).await;
}

/// Generates additional suggestions (up to `MAX_SUGGESTIONS`) for the last popup request.
pub async fn handle_more_suggestions(state: Arc<AppState>, popup_weak: Weak<PopupWindow>) {
    let trigger_start = Instant::now();
    cancel_active_request(&state);

    let (request, current_count, view) = {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let Some(session) = guard.as_mut() else {
            return;
        };
        let over_llm_limit = session.captured.text.expose().chars().count() > LLM_MAX_INPUT_CHARS;
        let current_count = session.suggestions.len();
        if over_llm_limit || current_count >= MAX_SUGGESTIONS {
            return;
        }
        session.view.status = PopupStatus::Working;
        session.view.status_text.clear();
        session.view.sync_more_button(false);
        let mut req = session.last_request.clone();
        req.primary_only = false;
        (req, current_count, session.view.clone())
    };

    push_popup_state(&popup_weak, &view);

    let (tx, rx) = mpsc::channel::<AssistEvent>(64);
    let req_id = state.assist.more(request, current_count, tx);
    {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(session) = guard.as_mut() {
            session.request_id = Some(req_id);
        }
    }

    let generation = state.current_popup_generation();
    stream_assist_events(
        state,
        popup_weak,
        req_id,
        rx,
        view,
        false,
        true,
        trigger_start,
        generation,
    )
    .await;
}

async fn start_followup_assist(
    state: Arc<AppState>,
    popup_weak: Weak<PopupWindow>,
    action: Action,
    instruction: Option<String>,
) {
    let trigger_start = Instant::now();
    cancel_active_request(&state);

    let (request, view) = {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let Some(session) = guard.as_mut() else {
            return;
        };

        let over_llm_limit = session.captured.text.expose().chars().count() > LLM_MAX_INPUT_CHARS;
        if over_llm_limit {
            session.view.status = PopupStatus::Done;
            session.view.status_text =
                format!("Select up to {LLM_MAX_INPUT_CHARS} characters for AI suggestions");
            session.view.sync_more_button(true);
            let view = session.view.clone();
            drop(guard);
            push_popup_state(&popup_weak, &view);
            return;
        }

        let request = match AssistRequest::new(
            action,
            session.captured.text.clone(),
            instruction.map(UserText::new),
        ) {
            Ok(req) => req,
            Err(ActionError::MissingInstruction) => return,
            Err(err) => {
                session.view.status_text = err.to_string();
                let view = session.view.clone();
                drop(guard);
                push_popup_state(&popup_weak, &view);
                return;
            }
        };

        session.last_request = request.clone();
        session.quick_fix = None;
        session.quick_fix_checked = false;
        session.suggestions.clear();

        session.view.status = if state.readiness().is_ready() {
            PopupStatus::Working
        } else {
            PopupStatus::NoModel
        };
        session.view.quick_fix = None;
        session.view.quick_fix_checked = false;
        session.view.cards.clear();
        session.view.status_text.clear();
        session.view.error_message.clear();
        session.view.error_retryable = false;
        session.view.error_show_setup = false;
        session.view.sync_more_button(false);

        (request, session.view.clone())
    };

    push_popup_state(&popup_weak, &view);

    let (tx, rx) = mpsc::channel::<AssistEvent>(64);
    let req_id = state.assist.start(request, tx);
    {
        let mut guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if let Some(session) = guard.as_mut() {
            session.request_id = Some(req_id);
        }
    }

    let generation = state.current_popup_generation();
    stream_assist_events(
        state,
        popup_weak,
        req_id,
        rx,
        view,
        false,
        false,
        trigger_start,
        generation,
    )
    .await;
}

#[allow(clippy::too_many_arguments)]
async fn stream_assist_events(
    state: Arc<AppState>,
    popup_weak: Weak<PopupWindow>,
    req_id: AssistRequestId,
    mut rx: mpsc::Receiver<AssistEvent>,
    initial_view: PopupState,
    over_llm_limit: bool,
    append_cache: bool,
    trigger_start: Instant,
    generation: u64,
) {
    let mut v = initial_view;
    let mut first_token_logged = false;

    if matches!(v.status, PopupStatus::Working) {
        let anchor = state
            .popup_session
            .lock()
            .ok()
            .and_then(|g| g.as_ref().and_then(|s| s.captured.anchor));
        underline::post_prefs(&state.prefs_now());
        underline::post_indicator(anchor, "loading", 1.0);
    }

    while let Some(event) = rx.recv().await {
        if !state.popup_generation_is_current(generation) {
            break;
        }
        {
            let guard = match state.popup_session.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            if !guard.as_ref().is_some_and(|s| s.request_id == Some(req_id)) {
                break;
            }
        }

        match event {
            AssistEvent::Started => {}
            AssistEvent::QuickFix(qf) => {
                tracing::info!(
                    trigger_to_quickfix_ms =
                        u64::try_from(trigger_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    has_quick_fix = qf.is_some(),
                    "quick_fix_ready"
                );
                v.quick_fix = qf.clone();
                v.quick_fix_checked = true;
                if let Ok(mut s) = state.popup_session.lock()
                    && let Some(session) = s.as_mut()
                {
                    session.quick_fix = qf;
                    session.quick_fix_checked = true;
                }
            }
            AssistEvent::NotEnglish => {
                v.status = PopupStatus::NotEnglish;
                v.quick_fix = None;
                v.quick_fix_checked = false;
            }
            AssistEvent::FromCache(items) => {
                tracing::info!(
                    action_to_render_ms =
                        u64::try_from(trigger_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                    cache_hit = true,
                    count = items.len(),
                    "cache_hit_rendered"
                );
                let cached_cards = items.iter().map(|text| PopupCard {
                    text: text.clone(),
                    status: CardStatus::Ready,
                });
                if append_cache {
                    v.cards.extend(cached_cards);
                } else {
                    v.cards = cached_cards.collect();
                }
                v.status_text = "From cache".to_string();
                v.status = PopupStatus::Done;
                if let Ok(mut s) = state.popup_session.lock()
                    && let Some(session) = s.as_mut()
                {
                    if append_cache {
                        session.suggestions.extend(items);
                    } else {
                        session.suggestions = items;
                    }
                }
            }
            AssistEvent::Token { index, text } => {
                if !first_token_logged {
                    first_token_logged = true;
                    tracing::info!(
                        trigger_to_first_token_ms =
                            u64::try_from(trigger_start.elapsed().as_millis()).unwrap_or(u64::MAX),
                        "first_token"
                    );
                }
                v.status = PopupStatus::Working;
                while v.cards.len() <= index {
                    v.cards.push(PopupCard {
                        text: String::new(),
                        status: CardStatus::Streaming,
                    });
                }
                v.cards[index].text.push_str(&text);
                v.cards[index].status = CardStatus::Streaming;
            }
            AssistEvent::SuggestionReady {
                index,
                text,
                truncated,
            } => {
                let elapsed =
                    u64::try_from(trigger_start.elapsed().as_millis()).unwrap_or(u64::MAX);
                if index == 0 {
                    tracing::info!(trigger_to_first_done_ms = elapsed, truncated, "first_done");
                } else {
                    tracing::info!(
                        index,
                        trigger_to_variant_done_ms = elapsed,
                        truncated,
                        "variant_done"
                    );
                }
                while v.cards.len() <= index {
                    v.cards.push(PopupCard {
                        text: String::new(),
                        status: CardStatus::Ready,
                    });
                }
                v.cards[index].text = text.clone();
                v.cards[index].status = if truncated {
                    CardStatus::Truncated
                } else {
                    CardStatus::Ready
                };
                if let Ok(mut s) = state.popup_session.lock()
                    && let Some(session) = s.as_mut()
                {
                    while session.suggestions.len() <= index {
                        session.suggestions.push(String::new());
                    }
                    session.suggestions[index] = text;
                }
            }
            AssistEvent::SuggestionRejected { index } => {
                if let Some(card) = v.cards.get_mut(index) {
                    card.text.clear();
                    card.status = CardStatus::Empty;
                }
            }
            AssistEvent::Finished => {
                if v.status == PopupStatus::Working || v.status == PopupStatus::LoadingModel {
                    v.status = PopupStatus::Done;
                }
                if let Ok(mut s) = state.popup_session.lock()
                    && let Some(session) = s.as_mut()
                    && session.request_id == Some(req_id)
                {
                    session.request_id = None;
                }
                underline::post_indicator(None, "none", 0.0);
            }
            AssistEvent::Error(msg) => {
                if !state.readiness().is_ready() {
                    // No-model state already offers a "Set up" affordance.
                    v.status = PopupStatus::NoModel;
                    v.error_retryable = false;
                    v.error_show_setup = false;
                } else {
                    v.status = PopupStatus::Error;
                    v.error_message = msg;
                    v.error_retryable = true;
                    v.error_show_setup = true;
                }
            }
        }

        v.sync_more_button(over_llm_limit);
        if let Ok(mut s) = state.popup_session.lock()
            && let Some(session) = s.as_mut()
        {
            session.view = v.clone();
        }
        push_popup_state(&popup_weak, &v);
    }
}

/// Replaces the target text when the user clicks Use/Copy on a suggestion card.
///
/// Feedback stays in the popup: the main window hides to the tray on close,
/// so failures and "Copied" confirmations are never toasted there. The
/// popup is only hidden after a successful replace.
pub async fn handle_use_suggestion(
    state: Arc<AppState>,
    // Retained for dispatch compatibility; popup feedback no longer
    // depends on the (possibly tray-hidden) main window.
    _main_weak: Weak<crate::MainWindow>,
    popup_weak: Weak<PopupWindow>,
    use_quick_fix: bool,
    index: usize,
) {
    cancel_active_request(&state);

    let (target, original, anchor, replacement) = {
        let guard = match state.popup_session.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        let Some(session) = guard.as_ref() else {
            return;
        };
        // Defence in depth behind the Slint gate: never apply a card
        // that is still streaming, retrying, or empty.
        if !use_quick_fix
            && session
                .view
                .cards
                .get(index)
                .is_some_and(|card| !card_is_usable(card))
        {
            return;
        }
        let text = if use_quick_fix {
            session.quick_fix.clone()
        } else {
            session.suggestions.get(index).cloned()
        };
        let Some(text) = text else {
            return;
        };
        if text.is_empty() {
            return;
        }
        (
            session.captured.target.clone(),
            session.captured.text.expose().to_string(),
            session.captured.anchor,
            text,
        )
    };

    let words = handcraft_core::autofix::changed_words(&original, &replacement).max(1);
    let process_name = format!("pid:{}", target.process_id);
    let bridge = Arc::clone(&state.bridge);
    let replacement_for_bridge = replacement.clone();
    let res =
        tokio::task::spawn_blocking(move || bridge.replace(&target, &replacement_for_bridge)).await;
    let anchor_point = anchor.map(|r| Point {
        x: r.x,
        y: r.y.saturating_add(r.height),
    });
    match res {
        Ok(Ok(ReplaceOutcome::Replaced)) => {
            hide_popup(&popup_weak);
            pill::post_status(handcraft_core::autofix::AutoStatus::Fixed { words }, anchor);
            let history = Arc::clone(&state.history);
            let st_clean = Arc::clone(&state);
            let model_id = state.current_model_id();
            let orig = original.clone();
            let fixed = replacement.clone();
            let count = u32::try_from(words).unwrap_or(u32::MAX);
            tokio::task::spawn_blocking(move || {
                if let Err(err) = history.add(
                    handcraft_core::history::HistorySource::Manual,
                    &process_name,
                    &model_id,
                    &orig,
                    &fixed,
                    count,
                ) {
                    tracing::warn!(error = %err, "failed to record manual fix history");
                }
                st_clean.record_storage_write_and_maybe_clean();
            });
        }
        Ok(Ok(ReplaceOutcome::CopiedToClipboard { .. })) => {
            // Keep the popup open with an in-popup confirmation.
            if let Ok(mut guard) = state.popup_session.lock()
                && let Some(session) = guard.as_mut()
            {
                session.view.status = PopupStatus::Done;
                session.view.status_text = "Copied to clipboard".to_string();
                let view = session.view.clone();
                drop(guard);
                push_popup_state(&popup_weak, &view);
            }
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "replace failed");
            show_error_popup(&popup_weak, &err.to_string(), anchor_point, true, false);
        }
        Err(err) => {
            tracing::error!(error = %err, "replace task panicked");
            show_error_popup(
                &popup_weak,
                "Applying the suggestion failed unexpectedly.",
                anchor_point,
                true,
                false,
            );
        }
    }
}

/// Cancels any active assist request and hides the popup window.
pub async fn handle_close_popup(state: Arc<AppState>, popup_weak: Weak<PopupWindow>) {
    cancel_active_request(&state);
    hide_popup(&popup_weak);
}

fn cancel_active_request(state: &AppState) -> bool {
    let req_id = match state.popup_session.lock() {
        Ok(mut g) => g.as_mut().and_then(|s| s.request_id.take()),
        Err(p) => p.into_inner().as_mut().and_then(|s| s.request_id.take()),
    };
    if let Some(id) = req_id {
        state.assist.cancel(id);
        true
    } else {
        false
    }
}

fn hide_popup(popup_weak: &Weak<PopupWindow>) {
    let weak = popup_weak.clone();
    // Intentionally ignore: UI event loop may be shutting down.
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(win) = weak.upgrade() {
            // Intentionally ignore: hiding popup is best-effort.
            let _ = win.hide();
        }
    });
}

/// Best-effort caret anchor for capture failures, where no capture
/// succeeded and therefore no anchor is known. `focus_rect` reports the
/// focused control's rectangle without reading its text; `(200, 200)`
/// is only the last resort when even that fails.
async fn caret_anchor_fallback(state: &AppState) -> Option<Point> {
    let bridge = Arc::clone(&state.bridge);
    match tokio::task::spawn_blocking(move || bridge.focus_rect()).await {
        Ok(Some(rect)) => Some(Point {
            x: rect.x,
            y: rect.y.saturating_add(rect.height),
        }),
        _ => None,
    }
}

fn show_error_popup(
    popup_weak: &Weak<PopupWindow>,
    msg: &str,
    anchor: Option<Point>,
    retryable: bool,
    show_setup: bool,
) {
    let view = PopupState {
        status: PopupStatus::Error,
        error_message: msg.to_string(),
        error_retryable: retryable,
        error_show_setup: show_setup,
        ..PopupState::default()
    };
    let anchor = anchor.unwrap_or(Point { x: 200, y: 200 });
    let pos = place_popup(
        anchor,
        physical_popup_size(
            popup_weak,
            Size {
                width: 440,
                height: 260,
            },
        ),
        work_area_for_point(anchor),
    );
    show_popup_at(popup_weak, &view, pos, false);
}

fn show_popup_at(
    popup_weak: &Weak<PopupWindow>,
    view: &PopupState,
    pos: Point,
    clear_instruction: bool,
) {
    let weak = popup_weak.clone();
    let view = view.clone();
    // Intentionally ignore: UI event loop may be shutting down.
    let _ = slint::invoke_from_event_loop(move || {
        let Some(win) = weak.upgrade() else {
            return;
        };
        if clear_instruction {
            win.set_instruction_text(SharedString::default());
        }
        apply_popup_state(&win, &view);
        // Focus the instruction field (or let the user Tab to an action) as
        // soon as the popup opens.
        win.set_focus_token(win.get_focus_token() + 1);
        win.window()
            .set_position(PhysicalPosition::new(pos.x, pos.y));
        // Intentionally ignore: showing popup is best-effort.
        let _ = win.show();
        win.set_acrylic(crate::ui::apply_window_glass(win.window()));
        crate::ui::remove_window_caption(win.window());
        win.set_window_active(true);
        win.global::<crate::SoundFx>().invoke_play("open".into());
    });
}

fn push_popup_state(popup_weak: &Weak<PopupWindow>, view: &PopupState) {
    let weak = popup_weak.clone();
    let view = view.clone();
    // Intentionally ignore: UI event loop may be shutting down.
    let _ = slint::invoke_from_event_loop(move || {
        if let Some(win) = weak.upgrade() {
            apply_popup_state(&win, &view);
        }
    });
}

fn bridge_error_message(err: &BridgeError) -> &'static str {
    match err {
        BridgeError::PasswordField => "Handcraft never reads password fields.",
        BridgeError::ElevatedTarget => "Can't edit text in apps running as administrator.",
        BridgeError::UnsupportedTarget(_) => "Terminals aren't supported.",
        BridgeError::EmptyText => "Select some text first.",
        _ => "Could not read text from the active window.",
    }
}

fn work_area_for_point(anchor: Point) -> Rect {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::Foundation::POINT;
        use windows_sys::Win32::Graphics::Gdi::{
            GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
        };

        let pt = POINT {
            x: anchor.x,
            y: anchor.y,
        };
        let monitor = MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST);
        if !monitor.is_null() {
            let mut info: MONITORINFO = std::mem::zeroed();
            info.cbSize = u32::try_from(std::mem::size_of::<MONITORINFO>()).unwrap_or(0);
            if GetMonitorInfoW(monitor, &mut info) != 0 {
                let r = info.rcWork;
                return Rect {
                    x: r.left,
                    y: r.top,
                    width: r.right.saturating_sub(r.left),
                    height: r.bottom.saturating_sub(r.top),
                };
            }
        }
    }
    #[cfg(not(windows))]
    let _ = anchor;

    Rect {
        x: 0,
        y: 0,
        width: 1920,
        height: 1040,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn popup_places_below_anchor_when_room_available() {
        let work_area = Rect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1040,
        };
        let popup = Size {
            width: 440,
            height: 300,
        };
        let anchor = Point { x: 200, y: 150 };

        let pos = place_popup(anchor, popup, work_area);
        assert_eq!(pos, Point { x: 200, y: 158 });
    }

    #[test]
    fn popup_flips_above_when_no_room_below() {
        let work_area = Rect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1040,
        };
        let popup = Size {
            width: 440,
            height: 300,
        };
        let anchor = Point { x: 500, y: 900 };

        let pos = place_popup(anchor, popup, work_area);
        assert_eq!(
            pos,
            Point {
                x: 500,
                y: 900 - POPUP_ANCHOR_GAP_PX - 300
            }
        );
    }

    #[test]
    fn popup_clamped_to_work_area_right_edge() {
        let work_area = Rect {
            x: 0,
            y: 0,
            width: 1920,
            height: 1040,
        };
        let popup = Size {
            width: 440,
            height: 300,
        };
        let anchor = Point { x: 1800, y: 200 };

        let pos = place_popup(anchor, popup, work_area);
        assert_eq!(
            pos,
            Point {
                x: 1920 - 440,
                y: 208
            }
        );
    }

    #[test]
    fn popup_on_second_monitor_with_negative_coords() {
        let work_area = Rect {
            x: -1920,
            y: 0,
            width: 1920,
            height: 1040,
        };
        let popup = Size {
            width: 440,
            height: 300,
        };

        // Anchor near the right edge of the left monitor (still negative X).
        let pos_right = place_popup(Point { x: -200, y: 200 }, popup, work_area);
        assert_eq!(pos_right, Point { x: -440, y: 208 });

        // Anchor beyond the left edge clamps to -1920.
        let pos_left = place_popup(Point { x: -2000, y: 200 }, popup, work_area);
        assert_eq!(pos_left, Point { x: -1920, y: 208 });

        // Anchor near the bottom flips above while preserving negative X.
        let pos_bottom = place_popup(Point { x: -1200, y: 900 }, popup, work_area);
        assert_eq!(pos_bottom, Point { x: -1200, y: 592 });
    }

    #[test]
    fn scale_popup_size_scales_logical_size_to_physical() {
        assert_eq!(
            scale_popup_size(
                Size {
                    width: 440,
                    height: 340
                },
                1.0
            ),
            Size {
                width: 440,
                height: 340
            }
        );
        assert_eq!(
            scale_popup_size(
                Size {
                    width: 440,
                    height: 340
                },
                1.25
            ),
            Size {
                width: 550,
                height: 425
            }
        );
        assert_eq!(
            scale_popup_size(
                Size {
                    width: 440,
                    height: 220
                },
                2.0
            ),
            Size {
                width: 880,
                height: 440
            }
        );
        assert_eq!(
            scale_popup_size(
                Size {
                    width: 440,
                    height: 340
                },
                0.0
            ),
            Size {
                width: 440,
                height: 340
            }
        );
    }

    #[test]
    fn single_line_preview_collapses_whitespace_and_truncates() {
        assert_eq!(
            single_line_preview("  hello\n\tworld   test ", 80),
            "hello world test"
        );
        assert_eq!(single_line_preview("abcdef", 4), "abcd…");
    }

    #[test]
    fn only_finished_cards_are_usable() {
        let ready = PopupCard {
            text: "fixed".to_string(),
            status: CardStatus::Ready,
        };
        let truncated = PopupCard {
            text: "cut off".to_string(),
            status: CardStatus::Truncated,
        };
        let streaming = PopupCard {
            text: "partial".to_string(),
            status: CardStatus::Streaming,
        };
        let retrying = PopupCard {
            text: "partial".to_string(),
            status: CardStatus::Retrying,
        };
        let empty_ready = PopupCard {
            text: "  ".to_string(),
            status: CardStatus::Ready,
        };
        assert!(card_is_usable(&ready));
        assert!(card_is_usable(&truncated));
        assert!(!card_is_usable(&streaming));
        assert!(!card_is_usable(&retrying));
        assert!(!card_is_usable(&empty_ready));
    }

    #[test]
    fn initial_status_shows_loading_model_on_cold_start_only() {
        assert_eq!(
            initial_popup_status(true, true, false, false),
            PopupStatus::LoadingModel
        );
        assert_eq!(
            initial_popup_status(true, true, true, false),
            PopupStatus::Working
        );
        // Cloud readiness has no local model to load.
        assert_eq!(
            initial_popup_status(true, false, false, false),
            PopupStatus::Working
        );
        assert_eq!(
            initial_popup_status(false, true, false, false),
            PopupStatus::NoModel
        );
        assert_eq!(
            initial_popup_status(true, true, false, true),
            PopupStatus::Done
        );
        // Both conditions: no engine wins over the over-limit state, so
        // the caller must not pair NoModel with over-limit guidance text.
        assert_eq!(
            initial_popup_status(false, true, false, true),
            PopupStatus::NoModel
        );
        assert_eq!(
            initial_popup_status(false, false, false, true),
            PopupStatus::NoModel
        );
    }

    #[test]
    fn blocklist_refusal_covers_never_list_only() {
        let rules = AppRules::default();
        for name in [
            "Alacritty.exe",
            "wezterm-gui.exe",
            "mintty.exe",
            "WindowsTerminal.exe",
            "1password.exe",
            "handcraft.exe",
        ] {
            assert!(
                popup_blocklist_refusal(&rules, name).is_some(),
                "{name} must be refused"
            );
        }
        assert!(popup_blocklist_refusal(&rules, "notepad.exe").is_none());
        // A genuine NEVER-list hit keeps the blocklist copy.
        assert_eq!(
            popup_blocklist_refusal(&rules, "WindowsTerminal.exe"),
            Some("Terminals and password managers aren't supported.")
        );
        // Unknown process (lookup failure, mapped to "") is fail-closed
        // but is not a blocklist hit, so it must not claim one.
        assert_eq!(
            popup_blocklist_refusal(&rules, ""),
            Some("Could not verify the active app; popup unavailable.")
        );
        assert_eq!(
            popup_blocklist_refusal(&rules, "  "),
            Some("Could not verify the active app; popup unavailable.")
        );
        // User-paused apps are an auto-mode concern, not a popup refusal.
        let paused = AppRules {
            blocked: vec!["code.exe".to_string()],
            ..AppRules::default()
        };
        assert!(popup_blocklist_refusal(&paused, "code.exe").is_none());
    }

    #[test]
    fn cancelled_status_text_is_visible_guidance() {
        assert_eq!(CANCELLED_STATUS_TEXT, "Cancelled — press Enter to generate");
    }
}
