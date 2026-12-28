//! The program of another language as a [`Host`]: a recipe can name operators of several
//! languages, whatever the language that starts the run.
//!
//! Core starts one program for each language and session, and one more for each worker of
//! `n_jobs`. Each call is one frame on its standard input and one answer on its standard
//! output. Numbers are little-endian, and matrices are binary64, row after row.
//!
//! - A call: four lengths in bytes as signed 64-bit integers, for the JSON fields of
//!   [`HostCall`], `x`, `y` and the state. A block that the call does not have has the length
//!   -1. Then these parts, in this order.
//! - An answer: the eight bytes of [`ANSWER_MARK`], two lengths for the JSON fields of
//!   [`HostAnswer`] and for its block (-1 without one), and these two parts. A failure is
//!   `{"error": {"message": ..., "refused": ...}}`, and the program goes on. With
//!   `"pruned": true` the operator ended its trial of a search.
//! - The first answer comes before any call: `{"protocol": 1, "language": "r",
//!   "version": "R 4.4.1"}`.
//!
//! What a library prints before an answer goes to the error output. The program ends when its
//! input does.

use std::collections::VecDeque;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use dag_ml_core::runtime::NumericMatrix;
use serde::Deserialize;

use super::host::{Host, HostAnswer, HostCall, HostError};

const PROTOCOL: u32 = 1;
const ANSWER_MARK: &[u8; 8] = b"N4AHOST1";
/// Lines of the error output that the message of a program that stopped repeats.
const LAST_LINES: usize = 12;

/// The program of one language. It starts with the first call.
pub struct HostProgram {
    language: String,
    program: PathBuf,
    arguments: Vec<String>,
    state: Mutex<State>,
    version: OnceLock<String>,
}

enum State {
    Waiting,
    Running(Box<Running>),
    /// Its fitted models are lost, so it does not start again.
    Stopped(String),
}

struct Running {
    child: Child,
    input: Option<BufWriter<ChildStdin>>,
    output: BufReader<ChildStdout>,
    errors: Receiver<String>,
    /// Home of an installation that Core prepared.
    _scratch: Option<tempfile::TempDir>,
}

#[derive(Deserialize)]
struct Greeting {
    protocol: u32,
    language: String,
    version: String,
}

#[derive(Deserialize)]
struct Failure {
    error: FailureText,
}

#[derive(Deserialize)]
struct FailureText {
    message: String,
    refused: bool,
    #[serde(default)]
    pruned: bool,
}

/// The variable that names the program of a language.
fn variable(language: &str) -> String {
    format!("NIRS4ALL_HOST_{}", language.to_uppercase())
}

/// How to give the program of a language.
pub(super) fn advice(language: &str) -> String {
    let program = match language {
        "python" => "a Python with the package `nirs4all-core`",
        "r" => "the `Rscript` of an R with the package `nirs4all`",
        "octave" => "an `octave-cli` with `+nirs4all` on its path",
        "javascript" => "a Node.js",
        _ => "a program that answers the frames of Core",
    };
    format!(
        "set `{}` to the path of {program}, or give this program in the call",
        variable(language)
    )
}

impl HostProgram {
    /// `program` is the path of the interpreter of `language`: `python`, `r` (its `Rscript`),
    /// `octave` or `javascript` (Node.js). It can be the `executable` of an installation that
    /// Core prepared. For another language, it is a program that answers the frames itself.
    pub fn new(language: impl Into<String>, program: impl Into<PathBuf>) -> Self {
        let language = language.into();
        let node = "import('nirs4all/host').then((host) => host.serve())";
        let arguments: &[&str] = match language.as_str() {
            "python" => &["-m", "nirs4all_core.host"],
            "r" => &["-e", "nirs4all::nirs4all_host()"],
            "octave" => &["--no-gui", "--quiet", "--eval", "nirs4all.serve_host()"],
            "javascript" => &["-e", node],
            _ => &[],
        };
        Self {
            language,
            program: program.into(),
            arguments: arguments.iter().map(ToString::to_string).collect(),
            state: Mutex::new(State::Waiting),
            version: OnceLock::new(),
        }
    }

    /// The program that the environment names for this language.
    pub(super) fn of_environment(language: &str) -> Option<Self> {
        let program = std::env::var_os(variable(language)).filter(|path| !path.is_empty())?;
        Some(Self::new(language, program))
    }

    fn command(&self) -> io::Result<(Command, Option<tempfile::TempDir>)> {
        #[cfg(target_os = "linux")]
        if self.language == "r" {
            if let Some(installed) = crate::r_provider::distribution(&self.program) {
                let scratch = tempfile::tempdir()?;
                let command = crate::r_provider::rscript(installed, scratch.path());
                let command = command.map_err(|error| io::Error::other(error.to_string()))?;
                return Ok((command, Some(scratch)));
            }
        }
        Ok((Command::new(&self.program), None))
    }

    fn start(&self) -> Result<Running, String> {
        let (language, program) = (&self.language, self.program.display());
        let failed = |error: io::Error| {
            let advice = advice(language);
            format!("the program of `{language}`, `{program}`, does not start: {error}. {advice}")
        };
        let (mut command, scratch) = self.command().map_err(failed)?;
        command
            .args(&self.arguments)
            // R translates its messages, and `HostError::is_refusal` reads the English ones.
            .env("LANGUAGE", "en")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        // Ctrl-C stops the caller, which then ends the program.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        #[cfg(windows)]
        {
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let flags = CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW;
            std::os::windows::process::CommandExt::creation_flags(&mut command, flags);
        }
        let mut child = command.spawn().map_err(failed)?;
        let input = child.stdin.take().map(BufWriter::new);
        let output = BufReader::new(child.stdout.take().expect("piped"));
        let errors = last_lines(child.stderr.take().expect("piped"));
        let mut running = Running {
            child,
            input,
            output,
            errors,
            _scratch: scratch,
        };
        let greeting =
            read_answer(&mut running.output).map_err(|_| running.ended(language, "started"))?;
        let greeting: Greeting = serde_json::from_slice(&greeting.0)
            .map_err(|error| format!("`{program}` is no program of `{language}`: {error}"))?;
        if greeting.protocol != PROTOCOL || &greeting.language != language {
            return Err(format!(
                "`{program}` answers for `{}` with version {} of the frames, and Core needs `{language}` with version {PROTOCOL}: install the same version of nirs4all in the two languages",
                greeting.language, greeting.protocol
            ));
        }
        let _ = self.version.set(greeting.version);
        Ok(running)
    }
}

impl Host for HostProgram {
    fn language(&self) -> &str {
        &self.language
    }

    fn call(&self, call: &HostCall<'_>) -> Result<HostAnswer, HostError> {
        let failed = |message: String| HostError {
            message,
            refused: false,
            pruned: false,
        };
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*state, State::Waiting) {
            *state = match self.start() {
                Ok(running) => State::Running(Box::new(running)),
                Err(message) => State::Stopped(message),
            };
        }
        let running = match &mut *state {
            State::Running(running) => running,
            State::Stopped(message) => return Err(failed(message.clone())),
            State::Waiting => unreachable!("the program has just started"),
        };
        let fields = serde_json::to_vec(call).map_err(|error| failed(error.to_string()))?;
        let (fields, block) = match running.ask(&fields, call) {
            Ok(answer) => answer,
            Err(_) => {
                let doing = format!("answered {:?} of `{}`", call.action, call.operator);
                let message = running.ended(&self.language, &doing);
                *state = State::Stopped(message.clone());
                return Err(failed(message));
            }
        };
        if let Ok(Failure { error }) = serde_json::from_slice(&fields) {
            return Err(HostError {
                message: error.message,
                refused: error.refused,
                pruned: error.pruned,
            });
        }
        HostAnswer::from_frame(&String::from_utf8_lossy(&fields), block.into())
    }

    /// A program answers one call at a time.
    fn worker(&self) -> Result<Option<Arc<dyn Host>>, HostError> {
        Ok(Some(Arc::new(Self {
            language: self.language.clone(),
            program: self.program.clone(),
            arguments: self.arguments.clone(),
            state: Mutex::new(State::Waiting),
            version: OnceLock::new(),
        })))
    }

    fn program(&self) -> Option<(PathBuf, String)> {
        Some((self.program.clone(), self.version.get()?.clone()))
    }
}

impl Running {
    fn ask(&mut self, fields: &[u8], call: &HostCall<'_>) -> io::Result<(Vec<u8>, Vec<u8>)> {
        let input = self.input.as_mut().expect("open until the end");
        let bytes = |matrix: Option<&NumericMatrix>| matrix.map(|m| size_of_val(&m.values[..]));
        let (x, y) = (call.rows.x, call.rows.y);
        let lengths = [
            Some(fields.len()),
            bytes(x),
            bytes(y),
            call.state.map(<[u8]>::len),
        ];
        for length in lengths {
            input.write_all(&length.map_or(-1, |length| length as i64).to_le_bytes())?;
        }
        input.write_all(fields)?;
        for value in [x, y].into_iter().flatten().flat_map(|m| &m.values) {
            input.write_all(&value.to_le_bytes())?;
        }
        input.write_all(call.state.unwrap_or_default())?;
        input.flush()?;
        read_answer(&mut self.output)
    }

    /// Why the program gives no answer any more.
    fn ended(&mut self, language: &str, doing: &str) -> String {
        self.stop();
        let status = self.child.wait();
        let status = status.map_or_else(|error| error.to_string(), |status| status.to_string());
        // A process that the program started can keep its error output open.
        let last = self.errors.recv_timeout(Duration::from_secs(1));
        let last = last.ok().filter(|text| !text.is_empty());
        let last = last.map_or_else(|| " without a message".into(), |text| format!(": {text}"));
        format!("the program of `{language}` stopped while it {doing} ({status}){last}")
    }

    /// The program ends with its input, and has two seconds for it.
    fn stop(&mut self) {
        // Its buffer has nothing: each call flushes it, or failed to.
        drop(self.input.take().map(BufWriter::into_parts));
        for _ in 0..100 {
            match self.child.try_wait() {
                Ok(None) => std::thread::sleep(Duration::from_millis(20)),
                _ => return,
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The JSON fields and the block of one answer.
fn read_answer(output: &mut impl BufRead) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut printed = Vec::new();
    while !printed.ends_with(ANSWER_MARK) {
        let mut byte = [0];
        output.read_exact(&mut byte)?;
        printed.push(byte[0]);
        if byte == *b"\n" {
            eprint!("{}", String::from_utf8_lossy(&printed));
            printed.clear();
        }
    }
    printed.truncate(printed.len() - ANSWER_MARK.len());
    if !printed.is_empty() {
        eprintln!("{}", String::from_utf8_lossy(&printed));
    }
    let mut lengths = [0; 16];
    output.read_exact(&mut lengths)?;
    let length = |bytes: &[u8]| i64::from_le_bytes(bytes.try_into().expect("8 bytes")).max(0);
    let mut part = |length: i64| -> io::Result<Vec<u8>> {
        // The memory grows with what comes, so a wrong length asks for nothing.
        let mut bytes = Vec::new();
        output
            .by_ref()
            .take(length as u64)
            .read_to_end(&mut bytes)?;
        match bytes.len() as i64 == length {
            true => Ok(bytes),
            false => Err(io::ErrorKind::UnexpectedEof.into()),
        }
    };
    Ok((part(length(&lengths[..8]))?, part(length(&lengths[8..]))?))
}

/// Show the error output of a program as it comes, and give its last lines when it ends.
fn last_lines(errors: impl Read + Send + 'static) -> Receiver<String> {
    let (send, receive) = channel();
    std::thread::spawn(move || {
        let mut last = VecDeque::new();
        for line in BufReader::new(errors).split(b'\n').map_while(Result::ok) {
            let line = String::from_utf8_lossy(&line).trim_end().to_string();
            eprintln!("{line}");
            last.push_back(line);
            if last.len() > LAST_LINES {
                last.pop_front();
            }
        }
        let _ = send.send(Vec::from(last).join("\n").trim().to_string());
    });
    receive
}

#[cfg(test)]
#[path = "host_process_tests.rs"]
mod tests;
