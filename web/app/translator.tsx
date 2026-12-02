"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import styles from "./translator.module.css";
import { ItalyFlag, UKFlag } from "./flags";
import {
  ArrowRightIcon,
  CheckIcon,
  CloseIcon,
  CopyIcon,
  HistoryIcon,
  SparkIcon,
  SpeakerIcon,
} from "./icons";

const MAX_CHARS = 2000;
const AUTO_TRANSLATE_DELAY = 700; // ms after the user stops typing

const EXAMPLES = [
  "Good morning, how are you?",
  "Can you help me find my keys?",
  "We will meet tomorrow morning at the station.",
  "I would like a cup of coffee, please.",
  "If you need anything, call me.",
];

/* ---------- recent translations, kept in this browser only ---------- */

type HistoryItem = { source: string; translation: string };

const HISTORY_KEY = "translator-history";
const HISTORY_SIZE = 5;
const EMPTY_HISTORY: HistoryItem[] = [];
const historyListeners = new Set<() => void>();
let historyCache: HistoryItem[] | null = null;

function readHistory(): HistoryItem[] {
  if (historyCache) return historyCache;
  try {
    const parsed = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
    historyCache = Array.isArray(parsed) ? parsed.slice(0, HISTORY_SIZE) : [];
  } catch {
    historyCache = [];
  }
  return historyCache;
}

function writeHistory(items: HistoryItem[]) {
  historyCache = items;
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(items));
  } catch {
    /* storage unavailable (private mode etc.) — keep it in memory only */
  }
  historyListeners.forEach((listener) => listener());
}

function subscribeHistory(listener: () => void) {
  historyListeners.add(listener);
  return () => historyListeners.delete(listener);
}

function addToHistory(item: HistoryItem) {
  const current = readHistory();
  const top = current[0];
  // While typing, each pause translates a longer version of the same sentence: replace instead of stacking.
  const continuesTop =
    top && (item.source.startsWith(top.source) || top.source.startsWith(item.source));
  const rest = (continuesTop ? current.slice(1) : current).filter((h) => h.source !== item.source);
  writeHistory([item, ...rest].slice(0, HISTORY_SIZE));
}

/* ---------- component ---------- */

export default function Translator() {
  const [input, setInput] = useState("");
  const [output, setOutput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [speaking, setSpeaking] = useState(false);

  const history = useSyncExternalStore(subscribeHistory, readHistory, () => EMPTY_HISTORY);
  const requestId = useRef(0);
  const lastTranslated = useRef("");
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  async function translate(raw: string) {
    const text = raw.trim();
    if (!text) return;
    if (text === lastTranslated.current && output) return;

    const id = ++requestId.current;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();
      if (id !== requestId.current) return; // a newer request superseded this one
      if (!res.ok) throw new Error(data.error ?? "Translation failed");
      lastTranslated.current = text;
      setOutput(data.translation);
      addToHistory({ source: text, translation: data.translation });
    } catch (e) {
      if (id !== requestId.current) return;
      setError(e instanceof Error ? e.message : "Translation failed");
    } finally {
      if (id === requestId.current) setLoading(false);
    }
  }

  // Translate automatically shortly after the user stops typing.
  useEffect(() => {
    if (!input.trim()) return;
    const timer = setTimeout(() => translate(input), AUTO_TRANSLATE_DELAY);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [input]);

  function handleChange(value: string) {
    setInput(value);
    if (!value.trim()) {
      requestId.current++; // drop any in-flight request
      lastTranslated.current = "";
      setOutput("");
      setError(null);
      setLoading(false);
    }
  }

  function pickText(text: string) {
    setInput(text);
    lastTranslated.current = "";
    translate(text);
    textareaRef.current?.focus();
  }

  function clear() {
    handleChange("");
    textareaRef.current?.focus();
  }

  async function copy() {
    if (!output) return;
    try {
      await navigator.clipboard.writeText(output);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* clipboard unavailable */
    }
  }

  function speak() {
    if (!output || typeof window === "undefined" || !("speechSynthesis" in window)) return;
    const synth = window.speechSynthesis;
    if (speaking) {
      synth.cancel();
      setSpeaking(false);
      return;
    }
    const utterance = new SpeechSynthesisUtterance(output);
    utterance.lang = "it-IT";
    const italianVoice = synth.getVoices().find((v) => v.lang.toLowerCase().startsWith("it"));
    if (italianVoice) utterance.voice = italianVoice;
    utterance.onend = () => setSpeaking(false);
    utterance.onerror = () => setSpeaking(false);
    synth.cancel();
    synth.speak(utterance);
    setSpeaking(true);
  }

  const nearLimit = input.length > MAX_CHARS * 0.9;

  return (
    <div className={styles.wrapper}>
      <div className={styles.card}>
        <div className={styles.tricolor} aria-hidden="true" />

        <div className={styles.langBar}>
          <div className={styles.lang}>
            <span className={styles.flag}>
              <UKFlag />
            </span>
            English
          </div>
          <span className={styles.langArrow} aria-hidden="true">
            <ArrowRightIcon size={16} />
          </span>
          <div className={styles.lang}>
            <span className={styles.flag}>
              <ItalyFlag />
            </span>
            Italiano
          </div>
        </div>

        <div className={styles.panes}>
          <section className={styles.pane} aria-label="English text">
            <textarea
              ref={textareaRef}
              className={styles.textarea}
              value={input}
              onChange={(e) => handleChange(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                  e.preventDefault();
                  lastTranslated.current = "";
                  translate(input);
                }
              }}
              placeholder="Type or paste English text…"
              maxLength={MAX_CHARS}
              autoFocus
              spellCheck
            />
            {input && (
              <button className={styles.clearButton} onClick={clear} aria-label="Clear text" title="Clear">
                <CloseIcon size={16} />
              </button>
            )}
            <div className={styles.paneFooter}>
              <span className={`${styles.counter} ${nearLimit ? styles.counterWarn : ""}`}>
                {input.length.toLocaleString()} / {MAX_CHARS.toLocaleString()}
              </span>
              <div className={styles.footerRight}>
                <kbd className={styles.kbd}>Ctrl</kbd>
                <kbd className={styles.kbd}>↵</kbd>
                <button
                  className={styles.primary}
                  onClick={() => {
                    lastTranslated.current = "";
                    translate(input);
                  }}
                  disabled={!input.trim() || loading}
                >
                  {loading ? <span className={styles.spinner} aria-hidden="true" /> : <SparkIcon size={16} />}
                  {loading ? "Translating" : "Translate"}
                </button>
              </div>
            </div>
          </section>

          <section className={`${styles.pane} ${styles.outputPane}`} aria-label="Italian translation">
            <div className={styles.output} aria-live="polite" aria-busy={loading}>
              {error ? (
                <div className={styles.error}>{error}</div>
              ) : loading && !output ? (
                <div className={styles.skeleton} aria-label="Translating">
                  <span />
                  <span />
                  <span />
                </div>
              ) : output ? (
                <p className={`${styles.outputText} ${loading ? styles.stale : ""}`}>{output}</p>
              ) : (
                <p className={styles.placeholder}>Translation</p>
              )}
            </div>
            <div className={styles.paneFooter}>
              <span />
              <div className={styles.footerRight}>
                <button
                  className={`${styles.iconButton} ${speaking ? styles.iconButtonActive : ""}`}
                  onClick={speak}
                  disabled={!output}
                  aria-label={speaking ? "Stop" : "Listen"}
                  title={speaking ? "Stop" : "Listen"}
                >
                  <SpeakerIcon size={17} />
                </button>
                <button
                  className={styles.iconButton}
                  onClick={copy}
                  disabled={!output}
                  aria-label="Copy translation"
                  title={copied ? "Copied" : "Copy"}
                >
                  {copied ? <CheckIcon size={17} /> : <CopyIcon size={17} />}
                </button>
              </div>
            </div>
          </section>
        </div>
      </div>

      <div className={styles.section}>
        <h2 className={styles.sectionTitle}>Try an example</h2>
        <div className={styles.chips}>
          {EXAMPLES.map((example) => (
            <button key={example} className={styles.chip} onClick={() => pickText(example)}>
              {example}
            </button>
          ))}
        </div>
      </div>

      {history.length > 0 && (
        <div className={styles.section}>
          <div className={styles.sectionHeader}>
            <h2 className={styles.sectionTitle}>
              <HistoryIcon size={15} /> Recent
            </h2>
            <button className={styles.textButton} onClick={() => writeHistory([])}>
              Clear
            </button>
          </div>
          <ul className={styles.history}>
            {history.map((item) => (
              <li key={item.source}>
                <button className={styles.historyItem} onClick={() => pickText(item.source)}>
                  <span className={styles.historySource}>{item.source}</span>
                  <span className={styles.historyTarget}>{item.translation}</span>
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
