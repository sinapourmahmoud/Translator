import Translator from "./translator";
import { ItalyFlag, UKFlag } from "./flags";
import { GitHubIcon } from "./icons";
import styles from "./page.module.css";

const REPO_URL = "https://github.com/sinapourmahmoud/Translator";

export default function Home() {
  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <div className={styles.brand}>
          <span className={styles.logo} aria-hidden="true">
            <span className={styles.logoFlag}>
              <UKFlag />
            </span>
            <span className={styles.logoFlag}>
              <ItalyFlag />
            </span>
          </span>
          <span className={styles.brandName}>Translator</span>
        </div>
        <a className={styles.githubLink} href={REPO_URL} target="_blank" rel="noreferrer">
          <GitHubIcon size={17} />
          <span>GitHub</span>
        </a>
      </header>

      <main className={styles.main}>
        <section className={styles.hero}>
          <span className={styles.badge}>Transformer · trained from scratch</span>
          <h1 className={styles.title}>
            English to <span className={styles.titleAccent}>Italian</span>
          </h1>
          <p className={styles.subtitle}>
            A neural translator built by hand in PyTorch and trained on nearly a million sentence pairs.
            Start typing — it translates as you go.
          </p>
        </section>

        <Translator />
      </main>

      <footer className={styles.footer}>
        <dl className={styles.stats}>
          <div>
            <dt>Parameters</dt>
            <dd>68.7M</dd>
          </div>
          <div>
            <dt>Training pairs</dt>
            <dd>962k</dd>
          </div>
          <div>
            <dt>Test BLEU</dt>
            <dd>28.2</dd>
          </div>
        </dl>
        <p className={styles.footnote}>
          Encoder–decoder Transformer · beam search · <a href={REPO_URL} target="_blank" rel="noreferrer">source code</a>
        </p>
      </footer>
    </div>
  );
}
