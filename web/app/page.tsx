import Translator from "./translator";
import styles from "./page.module.css";

export default function Home() {
  return (
    <main className={styles.main}>
      <div className={styles.intro}>
        <h1>Translator</h1>
        <p>English → Italian, powered by a Transformer trained from scratch.</p>
      </div>
      <Translator />
    </main>
  );
}
