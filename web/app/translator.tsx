"use client";

import { useState } from "react";
import styles from "./page.module.css";

const MAX_CHARS = 2000;

export default function Translator() {
  const [input, setInput] = useState("");
  const [output, setOutput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  async function translate() {
    const text = input.trim();
    if (!text || loading) return;

    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? "Translation failed");
      setOutput(data.translation);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Translation failed");
    } finally {
      setLoading(false);
    }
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

  function clear() {
    setInput("");
    setOutput("");
    setError(null);
  }

  return (
    <div className={styles.translator}>
      <div className={styles.panels}>
        <section className={styles.panel}>
          <header className={styles.panelHeader}>
            <span className={styles.lang}>English</span>
            {input && (
              <button className={styles.ghost} onClick={clear} aria-label="Clear text">
                Clear
              </button>
            )}
          </header>
          <textarea
            className={styles.textarea}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
                e.preventDefault();
                translate();
              }
            }}
            placeholder="Type something in English…"
            maxLength={MAX_CHARS}
            autoFocus
            spellCheck
          />
          <footer className={styles.panelFooter}>
            <span className={styles.muted}>
              {input.length} / {MAX_CHARS}
            </span>
          </footer>
        </section>

        <section className={`${styles.panel} ${styles.outputPanel}`}>
          <header className={styles.panelHeader}>
            <span className={styles.lang}>Italiano</span>
            {output && (
              <button className={styles.ghost} onClick={copy} aria-label="Copy translation">
                {copied ? "Copied" : "Copy"}
              </button>
            )}
          </header>
          <div className={styles.output} aria-live="polite">
            {loading ? (
              <span className={styles.muted}>Translating…</span>
            ) : error ? (
              <span className={styles.error}>{error}</span>
            ) : output ? (
              output
            ) : (
              <span className={styles.muted}>Translation will appear here</span>
            )}
          </div>
        </section>
      </div>

      <div className={styles.actions}>
        <span className={styles.muted}>Ctrl + Enter</span>
        <button
          className={styles.primary}
          onClick={translate}
          disabled={!input.trim() || loading}
        >
          {loading ? "Translating…" : "Translate"}
        </button>
      </div>
    </div>
  );
}
