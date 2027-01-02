import io
import base64
import requests
import re
import unicodedata
import pandas as pd
import streamlit as st
GITHUB_OWNER = st.secrets["GITHUB_OWNER"]
GITHUB_REPO = st.secrets["GITHUB_REPO"]
GITHUB_TOKEN = st.secrets["GITHUB_TOKEN"]
def load_csv_from_github(path):
    try:
        url = (
            f"https://raw.githubusercontent.com/"
            f"{GITHUB_OWNER}/"
            f"{GITHUB_REPO}/main/"
            f"{path}"
        )
        return pd.read_csv(
            url,
            sep=";",
            decimal=",",
            encoding="utf-8-sig"
        )
    except Exception as e:
        st.warning(
            f"Unable to load {path} from GitHub"
        )
        st.exception(e)
        return pd.DataFrame()
# ------------------------------------------------------------
# Config pagina
# ------------------------------------------------------------
st.set_page_config(
    page_title="Smash IT Model Lab by Davide Esposito",
    page_icon="🎾",
    layout="wide"
)
MODEL_LAB_VERSION = "17.1"

st.title("🎾 Smash IT Model Lab by Davide Esposito")
st.caption(
    f"Model Lab V{MODEL_LAB_VERSION} | Prediction Backtesting, "
    "Ex-post Evaluation & Model Calibration"
)
st.success("GitHub Secrets Loaded")
st.write(
    "Owner:",
    GITHUB_OWNER
)
st.write(
    "Repo:",
    GITHUB_REPO
)
st.write(
    "Token presente:",
    len(GITHUB_TOKEN) > 20
)
test_df = load_csv_from_github(
    "data/prediction_warehouse_master.csv"
)
st.write(
    "Rows in GitHub warehouse:",
    len(test_df)
)
# ------------------------------------------------------------
# Costanti TennisMyLife
# ------------------------------------------------------------
TML_DATA_FILES_API = "https://stats.tennismylife.org/api/data-files"
POINTS_PER_WIN = 25
# ------------------------------------------------------------
# Utility CSV
# ------------------------------------------------------------
def upload_csv_to_github(
    df,
    path,
    commit_message
):
    """
    Upload robusto di un CSV su GitHub.
    Se il file esiste già, recupera lo SHA aggiornato e lo sovrascrive.
    Gestisce anche un retry in caso di conflitto.
    """
    csv_buffer = io.StringIO()
    df.to_csv(
        csv_buffer,
        index=False,
        sep=";",
        decimal=","
    )
    content = base64.b64encode(
        csv_buffer
        .getvalue()
        .encode("utf-8-sig")
    ).decode("utf-8")
    url = (
        f"https://api.github.com/repos/"
        f"{GITHUB_OWNER}/"
        f"{GITHUB_REPO}/contents/"
        f"{path}"
    )
    headers = {
        "Authorization": f"token {GITHUB_TOKEN}",
        "Accept": "application/vnd.github+json"
    }
    branch = "main"
    def get_existing_sha():
        get_response = requests.get(
            url,
            headers=headers,
            params={
                "ref": branch
            }
        )
        if get_response.status_code == 200:
            return get_response.json().get(
                "sha"
            )
        if get_response.status_code == 404:
            return None
        st.error(
            f"Errore lettura file GitHub: {path}"
        )
        st.write(
            get_response.text
        )
        get_response.raise_for_status()
        return None
    sha = get_existing_sha()
    payload = {
        "message": commit_message,
        "content": content,
        "branch": branch
    }
    if sha:
        payload["sha"] = sha
    response = requests.put(
        url,
        headers=headers,
        json=payload
    )
    if response.status_code == 409:
        sha = get_existing_sha()
        if sha:
            payload["sha"] = sha
        response = requests.put(
            url,
            headers=headers,
            json=payload
        )
    if response.status_code not in [200, 201]:
        st.error(
            f"GitHub upload error {response.status_code} su {path}"
        )
        st.write(
            response.text
        )
        response.raise_for_status()
    return response.json()
def read_prediction_log(uploaded_file):
    """
    Legge il prediction_log.csv generato da Smash IT Optimizer.
    Il file viene esportato con:
    - separatore ;
    - decimale ,
    - encoding utf-8-sig
    """
    try:
        df = pd.read_csv(
            uploaded_file,
            sep=";",
            decimal=",",
            encoding="utf-8-sig"
        )
        if len(df.columns) == 1:
            uploaded_file.seek(0)
            df = pd.read_csv(
                uploaded_file,
                sep=",",
                decimal=".",
                encoding="utf-8-sig"
            )
        return df
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
from pathlib import Path
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
PRED_MASTER_FILE = (
    DATA_DIR / "prediction_warehouse_master.csv"
)
ACTUAL_MASTER_FILE = (
    DATA_DIR / "actual_results_master.csv"
)
CAPTURE_HISTORY_FILE = (
    DATA_DIR / "capture_rate_history.csv"
)
def safe_artifact_key(value):
    """
    Converte run_id o tournament name in una stringa sicura per path GitHub.
    """
    value = str(value)
    value = (
        value
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )
    value = re.sub(
        r"[^A-Za-z0-9_\-]+",
        "_",
        value
    )
    return value
def load_csv_from_github_optional(path):
    try:
        url = (
            f"https://raw.githubusercontent.com/"
            f"{GITHUB_OWNER}/"
            f"{GITHUB_REPO}/main/"
            f"{path}"
        )
        response = requests.get(
            url,
            timeout=30
        )
        if response.status_code == 404:
            return pd.DataFrame()
        response.raise_for_status()
        return pd.read_csv(
            io.StringIO(response.text),
            sep=";",
            decimal=",",
            encoding="utf-8-sig"
        )
    except Exception:
        return pd.DataFrame()
def save_ideal_backtest_artifacts(
    run_id,
    ideal_pool,
    ideal_team_df,
    actual_pool,
    actual_ideal_team_df,
    missed_df,
    selected_not_ideal_df
):
    """
    Salva su GitHub i dataframe di dettaglio del backtest.
    """
    artifact_key = safe_artifact_key(
        run_id
    )
    base_path = (
        f"data/ideal_backtest/{artifact_key}"
    )
    artifacts = {
        "ideal_pool.csv": ideal_pool,
        "suggested_team.csv": ideal_team_df,
        # Legacy-compatible copy for previously implemented readers.
        "expected_team.csv": ideal_team_df,
        "actual_pool.csv": actual_pool,
        "true_ideal_team.csv": actual_ideal_team_df,
        "missed_true_ideal_players.csv": missed_df,
        "selected_not_ideal_players.csv": selected_not_ideal_df,
    }
    for file_name, df in artifacts.items():
        if df is None:
            continue
        if isinstance(df, pd.DataFrame) and not df.empty:
            upload_csv_to_github(
                df=df,
                path=f"{base_path}/{file_name}",
                commit_message=(
                    f"Update Ideal Backtest artifact "
                    f"{artifact_key} {file_name} "
                    f"{pd.Timestamp.now()}"
                )
            )
def load_ideal_backtest_artifacts(run_id):
    """
    Carica da GitHub i dataframe di dettaglio per un run già analizzato.
    """
    artifact_key = safe_artifact_key(
        run_id
    )
    base_path = (
        f"data/ideal_backtest/{artifact_key}"
    )
    return {
        "ideal_pool": load_csv_from_github_optional(
            f"{base_path}/ideal_pool.csv"
        ),
        "suggested_team": load_csv_from_github_optional(
            f"{base_path}/suggested_team.csv"
        ),
        "expected_team": load_csv_from_github_optional(
            f"{base_path}/expected_team.csv"
        ),
        "actual_pool": load_csv_from_github_optional(
            f"{base_path}/actual_pool.csv"
        ),
        "true_ideal_team": load_csv_from_github_optional(
            f"{base_path}/true_ideal_team.csv"
        ),
        "missed_true_ideal_players": load_csv_from_github_optional(
            f"{base_path}/missed_true_ideal_players.csv"
        ),
        "selected_not_ideal_players": load_csv_from_github_optional(
            f"{base_path}/selected_not_ideal_players.csv"
        ),
    }
def load_capture_history():
    try:
        return load_csv_from_github(
            "data/capture_rate_history.csv"
        )
    except Exception:
        return pd.DataFrame()
def save_capture_history(df):
    try:
        upload_csv_to_github(
            df=df,
            path="data/capture_rate_history.csv",
            commit_message=(
                f"Update Capture Rate History "
                f"{pd.Timestamp.now()}"
            )
        )
        return True
    except Exception as e:
        st.warning(
            "Capture Rate History non salvato su GitHub."
        )
        st.write(
            str(e)
        )
        return False
def load_prediction_master():
    try:
        return load_csv_from_github(
            "data/prediction_warehouse_master.csv"
        )
    except Exception as e:
        st.error(
            f"Errore caricamento warehouse GitHub: {e}"
        )
        return pd.DataFrame()
def save_prediction_master(df):
    upload_csv_to_github(
        df=df,
        path="data/prediction_warehouse_master.csv",
        commit_message=(
            f"Update Warehouse "
            f"{pd.Timestamp.now()}"
        )
    )
def load_actual_master():
    """Carica gli actual persistenti da GitHub, con fallback locale."""
    github_df = load_csv_from_github_optional(
        "data/actual_results_master.csv"
    )
    if not github_df.empty:
        return github_df
    if ACTUAL_MASTER_FILE.exists():
        try:
            return pd.read_csv(
                ACTUAL_MASTER_FILE,
                sep=";",
                decimal=",",
                encoding="utf-8-sig"
            )
        except Exception:
            pass
    return pd.DataFrame()
def save_actual_master(df):
    """Salva gli actual sia localmente sia su GitHub."""
    df.to_csv(
        ACTUAL_MASTER_FILE,
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
        index=False
    )
    upload_csv_to_github(
        df=df,
        path="data/actual_results_master.csv",
        commit_message=f"Update Actual Results Master {pd.Timestamp.now()}"
    )
PRED_KEYS = [
    "run_id",
    "run_timestamp",
    "tournament",
    "year",
    "strategy",
    "player_norm"
]
ACTUAL_KEYS = [
    "tourney_name",
    "tourney_date",
    "winner_name",
    "loser_name",
    "round"
]
def merge_actual_results(
    master_df,
    new_df
):
    merged = pd.concat(
        [
            master_df,
            new_df
        ],
        ignore_index=True
    )
    merged = merged.drop_duplicates(
        subset=ACTUAL_KEYS,
        keep="last"
    )
    return merged
def get_existing_tournaments(
    master_df
):
    if master_df.empty:
        return []
    if "tournament" not in master_df.columns:
        return []
    return sorted(
        master_df["tournament"]
        .dropna()
        .unique()
        .tolist()
    )
def merge_prediction_log(
    master_df,
    new_df,
    replace_tournament=False
):
    if new_df is None or new_df.empty:
        return master_df.copy()
    new_df = new_df.copy()
    tournament = (
        str(
            new_df["tournament"].iloc[0]
        )
        .strip()
    )
    year = int(
        pd.to_numeric(
            new_df["year"].iloc[0],
            errors="coerce"
        )
    )
    new_df["tournament"] = (
        new_df["tournament"]
        .astype(str)
        .str.strip()
    )
    new_df["year"] = pd.to_numeric(
        new_df["year"],
        errors="coerce"
    ).fillna(0).astype(int)
    if master_df is None or master_df.empty:
        return new_df.copy()
    master_df = master_df.copy()
    master_df["tournament"] = (
        master_df["tournament"]
        .astype(str)
        .str.strip()
    )
    master_df["year"] = pd.to_numeric(
        master_df["year"],
        errors="coerce"
    ).fillna(0).astype(int)
    if replace_tournament:
        before_rows = len(
            master_df
        )
        master_df = master_df[
            ~(
                (
                    master_df["tournament"] == tournament
                )
                &
                (
                    master_df["year"] == year
                )
            )
        ].copy()
        removed_rows = (
            before_rows
            -
            len(master_df)
        )
        st.info(
            f"Replace Existing: rimosse {removed_rows} righe esistenti per {tournament} {year}."
        )
    merged = pd.concat(
        [
            master_df,
            new_df
        ],
        ignore_index=True
    )
    merged = merged.drop_duplicates(
        subset=PRED_KEYS,
        keep="last"
    )
    return merged
def read_tennismylife_csv(uploaded_file):
    """
    Legge un CSV TennisMyLife.
    I file TennisMyLife annuali normalmente usano:
    - separatore ,
    - decimale .
    """
    try:
        df = pd.read_csv(
            uploaded_file,
            sep=",",
            decimal=".",
            encoding="utf-8-sig"
        )
        if len(df.columns) == 1:
            uploaded_file.seek(0)
            df = pd.read_csv(
                uploaded_file,
                sep=";",
                decimal=",",
                encoding="utf-8-sig"
            )
        return df
    except Exception:
        uploaded_file.seek(0)
        return pd.read_csv(uploaded_file)
def read_tennismylife_bytes(content: bytes):
    """
    Legge un CSV TennisMyLife scaricato via URL.
    """
    buffer = io.BytesIO(content)
    try:
        df = pd.read_csv(
            buffer,
            sep=",",
            decimal=".",
            encoding="utf-8-sig"
        )
        if len(df.columns) == 1:
            buffer.seek(0)
            df = pd.read_csv(
                buffer,
                sep=";",
                decimal=",",
                encoding="utf-8-sig"
            )
        return df
    except Exception:
        buffer.seek(0)
        return pd.read_csv(buffer)
def show_dataframe_diagnostics(df: pd.DataFrame, title: str):
    """
    Mostra diagnostica semplice del dataframe caricato.
    """
    st.markdown(f"### {title}")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Rows", len(df))
    with c2:
        st.metric("Columns", len(df.columns))
    with st.expander("Columns found"):
        cols_df = pd.DataFrame(
            {
                "column_index": range(1, len(df.columns) + 1),
                "column_name": df.columns.tolist()
            }
        )
        st.dataframe(
            cols_df,
            use_container_width=True,
            hide_index=True
        )
def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(
        index=False,
        sep=";",
        decimal=",",
        encoding="utf-8-sig"
    ).encode("utf-8-sig")
def ensure_numeric(df: pd.DataFrame, cols):
    """
    Converte in numerico le colonne indicate, se presenti.
    """
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(
                out[c],
                errors="coerce"
            )
    return out
# ------------------------------------------------------------
# Utility TennisMyLife Dynamic
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_tml_catalog():
    """
    Scarica il catalogo dinamico dei file TennisMyLife.
    """
    response = requests.get(
        TML_DATA_FILES_API,
        timeout=30
    )
    response.raise_for_status()
    data = response.json()
    files = data.get("files", [])
    return pd.DataFrame(files)
@st.cache_data(show_spinner=False)
def download_tml_csv_from_url(url: str):
    """
    Scarica un CSV TennisMyLife da URL e lo converte in dataframe.
    """
    response = requests.get(
        url,
        timeout=60
    )
    response.raise_for_status()
    return read_tennismylife_bytes(response.content)
def find_tml_season_url(catalog_df: pd.DataFrame, year: int):
    """
    Trova nel catalogo TennisMyLife il file ATP annuale, es. 2026.csv.
    Evita i file Challenger quando possibile.
    """
    if catalog_df.empty:
        return None, None
    if "name" not in catalog_df.columns or "url" not in catalog_df.columns:
        return None, None
    target_name = f"{int(year)}.csv"
    exact = catalog_df[
        catalog_df["name"].astype(str).str.lower() == target_name.lower()
    ].copy()
    if not exact.empty:
        row = exact.iloc[0]
        return row["url"], row["name"]
    contains = catalog_df[
    catalog_df["name"].astype(str).str.contains(str(year), case=False, na=False)
    & ~catalog_df["name"].astype(str).str.contains("challenger", case=False, na=False)
    & catalog_df["name"].astype(str).str.endswith(".csv")
].copy()
    if not contains.empty:
        row = contains.iloc[0]
        return row["url"], row["name"]
    return None, None
def find_tml_ongoing_url(catalog_df: pd.DataFrame):
    """
    Trova nel catalogo TennisMyLife il file ATP ongoing_tourneys.csv.
    Esclude i file Challenger e restituisce:
    - URL del file;
    - nome del file.
    """
    if catalog_df is None or catalog_df.empty:
        return None, None
    required_columns = {"name", "url"}
    if not required_columns.issubset(catalog_df.columns):
        return None, None
    names = (
        catalog_df["name"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )
    preferred_names = (
        "ongoing_tourneys.csv",
        "ongoing_tournaments.csv",
        "atp_ongoing_tourneys.csv",
    )
    for preferred_name in preferred_names:
        exact = catalog_df[names.eq(preferred_name)].copy()
        if not exact.empty:
            row = exact.iloc[0]
            return row["url"], row["name"]
    fallback = catalog_df[
        names.str.contains("ongoing", case=False, na=False)
        & names.str.endswith(".csv", na=False)
        & ~names.str.contains(
            "challenger|ch_ongoing|ongoing_ch",
            case=False,
            na=False,
            regex=True,
        )
    ].copy()
    if not fallback.empty:
        row = fallback.iloc[0]
        return row["url"], row["name"]
    return None, None
def get_years_from_prediction_data():
    """
    Estrae gli anni disponibili dal Prediction Warehouse o dal singolo prediction_log.
    """
    if "prediction_log_master" in st.session_state:
        df = st.session_state["prediction_log_master"]
    elif "prediction_log" in st.session_state:
        df = st.session_state["prediction_log"]
    else:
        return []
    if "year" not in df.columns:
        return []
    years = (
        pd.to_numeric(df["year"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    return sorted(years)
# ------------------------------------------------------------
# Utility Actual Results
# ------------------------------------------------------------
def build_actual_tournament_summary(actual_df: pd.DataFrame):
    """
    Costruisce un riepilogo per torneo dai dati TennisMyLife.
    """
    if "tourney_name" not in actual_df.columns:
        return pd.DataFrame()
    agg_dict = {}
    if "match_num" in actual_df.columns:
        agg_dict["matches"] = ("match_num", "count")
    else:
        agg_dict["matches"] = ("tourney_name", "count")
    if "winner_name" in actual_df.columns:
        agg_dict["unique_winners"] = ("winner_name", "nunique")
    if "loser_name" in actual_df.columns:
        agg_dict["unique_losers"] = ("loser_name", "nunique")
    if "surface" in actual_df.columns:
        agg_dict["surface"] = ("surface", "first")
    if "draw_size" in actual_df.columns:
        agg_dict["draw_size"] = ("draw_size", "first")
    if "tourney_level" in actual_df.columns:
        agg_dict["tourney_level"] = ("tourney_level", "first")
    if "tourney_date" in actual_df.columns:
        agg_dict["first_date"] = ("tourney_date", "min")
        agg_dict["last_date"] = ("tourney_date", "max")
    summary = (
        actual_df
        .groupby("tourney_name", dropna=False)
        .agg(**agg_dict)
        .reset_index()
        .sort_values("matches", ascending=False)
    )
    return summary
def build_actual_player_wins(actual_df: pd.DataFrame):
    """
    Calcola wins e actual points per player.
    """
    if "winner_name" not in actual_df.columns:
        return pd.DataFrame()
    base = actual_df.copy()
    group_cols = ["winner_name"]
    agg_dict = {
        "wins": ("winner_name", "count")
    }
    if "tourney_name" in base.columns:
        agg_dict["tournaments_won_matches"] = ("tourney_name", "nunique")
    if "surface" in base.columns:
        agg_dict["surfaces"] = ("surface", lambda x: ", ".join(sorted(set(x.dropna().astype(str)))))
    if "round" in base.columns:
        agg_dict["rounds_won"] = ("round", lambda x: ", ".join(sorted(set(x.dropna().astype(str)))))
    player_wins = (
        base
        .groupby(group_cols, dropna=False)
        .agg(**agg_dict)
        .reset_index()
        .rename(columns={"winner_name": "player"})
    )
    player_wins["actual_points"] = player_wins["wins"] * POINTS_PER_WIN
    player_wins = player_wins.sort_values(
        ["actual_points", "wins"],
        ascending=[False, False]
    )
    return player_wins
# ------------------------------------------------------------
# Prediction vs Actual Global
# ------------------------------------------------------------
def build_prediction_vs_actual_global(
    pred_df: pd.DataFrame,
    actual_df: pd.DataFrame
):
    if "player" not in pred_df.columns:
        return pd.DataFrame()
    if "expected_points" not in pred_df.columns:
        return pd.DataFrame()
    actual_wins = build_actual_player_wins(
        actual_df
    )
    if actual_wins.empty:
        return pd.DataFrame()
    pred_norm = pred_df.copy()
    pred_norm["player_norm"] = (
        pred_norm["player"]
        .apply(
            normalize_player_name
        )
    )
    prediction_summary = (
        pred_norm
        .groupby(
            [
                "player_norm"
            ],
            dropna=False
        )
        .agg(
            player=("player", "first"),
            expected_points=("expected_points", "sum"),
            selections=("player", "count")
        )
        .reset_index()
    )
    actual_wins = actual_wins.copy()
    actual_wins["player_norm"] = (
        actual_wins["player"]
        .apply(
            normalize_player_name
        )
    )
    actual_wins_norm = (
        actual_wins
        .groupby(
            [
                "player_norm"
            ],
            dropna=False
        )
        .agg(
            actual_player=("player", "first"),
            wins=("wins", "sum"),
            actual_points=("actual_points", "sum")
        )
        .reset_index()
    )
    merged = pd.merge(
        prediction_summary,
        actual_wins_norm[
            [
                "player_norm",
                "actual_player",
                "wins",
                "actual_points"
            ]
        ],
        on="player_norm",
        how="left"
    )
    merged["wins"] = (
        merged["wins"]
        .fillna(0)
    )
    merged["actual_points"] = (
        merged["actual_points"]
        .fillna(0)
    )
    merged["prediction_error"] = (
        merged["actual_points"]
        -
        merged["expected_points"]
    )
    merged["efficiency_ratio"] = (
        merged["actual_points"]
        /
        merged["expected_points"]
    )
    merged["efficiency_ratio"] = (
        merged["efficiency_ratio"]
        .replace(
            [
                float("inf")
            ],
            0
        )
        .fillna(0)
    )
    merged = merged.sort_values(
        "prediction_error",
        ascending=False
    )
    merged["expected_points"] = (
        merged["expected_points"]
        .round(1)
    )
    merged["actual_points"] = (
        merged["actual_points"]
        .round(1)
    )
    merged["prediction_error"] = (
        merged["prediction_error"]
        .round(1)
    )
    merged["efficiency_ratio"] = (
        merged["efficiency_ratio"]
        .round(2)
    )
    merged["actual_minus_expected"] = (
        merged["actual_points"]
        -
        merged["expected_points"]
    )
    return merged
def filter_actuals_by_tournament(
    actual_df: pd.DataFrame,
    tournament_filter: str
):
    """
    Filtra actual_df per torneo se richiesto.
    """
    if tournament_filter == "All Tournaments":
        return actual_df.copy()
    if "tourney_name" not in actual_df.columns:
        return actual_df.copy()
    return actual_df[
        actual_df["tourney_name"].astype(str)
        == tournament_filter
    ].copy()
# ------------------------------------------------------------
# Tournament Mapping
# ------------------------------------------------------------
def normalize_text_key(value):
    """
    Crea una chiave robusta:
    - minuscolo
    - rimozione accenti
    - rimozione apostrofi, trattini, spazi, simboli
    """
    if pd.isna(value):
        return ""
    text = str(value).strip().lower()
    text = unicodedata.normalize(
        "NFKD",
        text
    ).encode(
        "ascii",
        "ignore"
    ).decode(
        "ascii"
    )
    text = text.replace("&", "and")
    text = re.sub(
        r"[^a-z0-9]+",
        "",
        text
    )
    return text
TOURNAMENT_CANONICAL_MAP = {
    # --------------------------------------------------------
    # Slam
    # --------------------------------------------------------
    "australianopen": "australianopen",
    "rolandgarros": "rolandgarros",
    "frenchopen": "rolandgarros",
    "wimbledon": "wimbledon",
    "usopen": "usopen",
    # --------------------------------------------------------
    # Masters 1000
    # --------------------------------------------------------
    "indianwells": "indianwells",
    "indianwellsmasters": "indianwells",
    "miami": "miami",
    "miamimasters": "miami",
    "montecarlo": "montecarlo",
    "montecarlomasters": "montecarlo",
    "madrid": "madrid",
    "madridmasters": "madrid",
    "roma": "rome",
    "rome": "rome",
    "romemasters": "rome",
    "internazionalibnlditalia": "rome",
    "cincinnati": "cincinnati",
    "cincinnatimasters": "cincinnati",
    "shanghai": "shanghai",
    "shanghaimasters": "shanghai",
    "parigibercy": "paris",
    "paris": "paris",
    "parismasters": "paris",
    "torontomontreal": "canada",
    "toronto": "canada",
    "torontomasters": "canada",
    "montreal": "canada",
    "montrealmasters": "canada",
    "canadamasters": "canada",
    "canadianmasters": "canada",
    # --------------------------------------------------------
    # ATP Finals
    # --------------------------------------------------------
    "nittoatpfinals": "atpfinals",
    "atpfinals": "atpfinals",
    "tourfinals": "atpfinals",
    # --------------------------------------------------------
    # ATP 500 / 250 - nomi italiani vs TennisMyLife
    # --------------------------------------------------------
    "amburgo": "hamburg",
    "hamburg": "hamburg",
    "barcellona": "barcelona",
    "barcelona": "barcelona",
    "basilea": "basel",
    "basel": "basel",
    "ginevra": "geneva",
    "geneva": "geneva",
    "lione": "lyon",
    "lyon": "lyon",
    "monaco": "munich",
    "munich": "munich",
    "pechino": "beijing",
    "beijing": "beijing",
    "stoccolma": "stockholm",
    "stockholm": "stockholm",
    "queens": "queens",
    "queensclub": "queens",
    "london": "queens",
    "shertogenbosch": "hertogenbosch",
    "hertogenbosch": "hertogenbosch",
    "sherogenbosch": "hertogenbosch",
    # Winston-Salem aliases
    "winstonsalem": "winstonsalem",
    "winstonsalemopen": "winstonsalem",
    "atpwinstonsalem": "winstonsalem",
    "winstonsalematp": "winstonsalem",
    # --------------------------------------------------------
    # Tornei che normalmente coincidono già
    # --------------------------------------------------------
    "acapulco": "acapulco",
    "adelaide": "adelaide",
    "almaty": "almaty",
    "auckland": "auckland",
    "bastad": "bastad",
    "brisbane": "brisbane",
    "bruxelles": "brussels",
    "brussels": "brussels",
    "bucharest": "bucharest",
    "buenosaires": "buenosaires",
    "chengdu": "chengdu",
    "dallas": "dallas",
    "delraybeach": "delraybeach",
    "doha": "doha",
    "dubai": "dubai",
    "eastbourne": "eastbourne",
    "estoril": "estoril",
    "gstaad": "gstaad",
    "halle": "halle",
    "hangzhou": "hangzhou",
    "hongkong": "hongkong",
    "houston": "houston",
    "kitzbuhel": "kitzbuhel",
    "loscabos": "loscabos",
    "mallorca": "mallorca",
    "marrakech": "marrakech",
    "montpellier": "montpellier",
    "riodejaneiro": "riodejaneiro",
    "rotterdam": "rotterdam",
    "santiago": "santiago",
    "stuttgart": "stuttgart",
    "tokyo": "tokyo",
    "umag": "umag",
    "vienna": "vienna",
    "washington": "washington",  
}
def normalize_tournament_name(name):
    """Normalizza il nome torneo tra Optimizer e TennisMyLife."""
    key = normalize_text_key(name)
    if not key:
        return ""
    if key in TOURNAMENT_CANONICAL_MAP:
        return TOURNAMENT_CANONICAL_MAP[key]
    candidates = [key]
    if key.startswith("atp") and len(key) > 3:
        candidates.append(key[3:])
    generic_suffixes = (
        "championships", "championship", "tournament", "tennis",
        "masters", "master", "open", "atp",
    )
    for candidate in candidates:
        simplified = candidate
        changed = True
        while changed:
            changed = False
            if simplified in TOURNAMENT_CANONICAL_MAP:
                return TOURNAMENT_CANONICAL_MAP[simplified]
            for suffix in generic_suffixes:
                if simplified.endswith(suffix) and len(simplified) > len(suffix):
                    simplified = simplified[:-len(suffix)]
                    changed = True
                    break
        if simplified in TOURNAMENT_CANONICAL_MAP:
            return TOURNAMENT_CANONICAL_MAP[simplified]
        if "winstonsalem" in simplified:
            return "winstonsalem"
    return key
def build_tournament_mapping(pred_df, actual_df):
    """
    Costruisce una tabella di mapping tra i nomi torneo del Prediction Warehouse
    e i nomi torneo presenti nel database TennisMyLife.
    """
    pred_tournaments = []
    if "tournament" in pred_df.columns:
        pred_tournaments = sorted(
            pred_df["tournament"]
            .dropna()
            .astype(str)
            .unique()
        )
    actual_tournaments = []
    if "tourney_name" in actual_df.columns:
        actual_tournaments = sorted(
            actual_df["tourney_name"]
            .dropna()
            .astype(str)
            .unique()
        )
    mapping_rows = []
    for pred_name in pred_tournaments:
        pred_norm = normalize_tournament_name(pred_name)
        matches = []
        for actual_name in actual_tournaments:
            actual_norm = normalize_tournament_name(actual_name)
            if pred_norm == actual_norm:
                matches.append(actual_name)
        mapping_rows.append(
            {
                "prediction_tournament": pred_name,
                "matched_actual_tournaments": ", ".join(matches),
                "matched_count": len(matches),
            }
        )
    return pd.DataFrame(mapping_rows)
# ------------------------------------------------------------
# Player Matching between Predictions and Actuals
# ------------------------------------------------------------
def normalize_player_name(name):
    """
    Normalizza il nome player per confronti robusti:
    - minuscolo
    - rimozione accenti
    - conversione spazi speciali
    - rimozione punteggiatura non significativa
    - compressione spazi multipli
    """
    if pd.isna(name):
        return ""
    name = str(name)
    name = unicodedata.normalize(
        "NFKC",
        name
    )
    name = (
        name
        .replace("\u00a0", " ")
        .replace("\u200b", " ")
        .replace("\ufeff", " ")
    )
    name = unicodedata.normalize(
        "NFKD",
        name
    ).encode(
        "ascii",
        "ignore"
    ).decode(
        "ascii"
    )
    name = name.lower().strip()
    replacements = {
        "-": " ",
        ".": "",
        "'": "",
        "’": "",
        "`": "",
        "´": "",
    }
    for old, new in replacements.items():
        name = name.replace(
            old,
            new
        )
    name = re.sub(
        r"[^a-z0-9 ]+",
        " ",
        name
    )
    name = " ".join(
        name.split()
    )
    return name
PLAYER_ALIAS_MAP = {
    "daniel merida aguilar": [
        "daniel merida aguilar",
        "daniel merida"
    ],
}
def get_player_lookup_keys(player_norm):
    """
    Restituisce tutte le chiavi normalizzate da usare per cercare un player
    negli actual results.
    """
    aliases = PLAYER_ALIAS_MAP.get(
        player_norm,
        [
            player_norm
        ]
    )
    return [
        normalize_player_name(alias)
        for alias in aliases
        if normalize_player_name(alias)
    ]
def build_predicted_players_actual_match(
    pred_df: pd.DataFrame,
    actual_df: pd.DataFrame
):
    """
    Cerca tutti i player del Prediction Warehouse negli actual TennisMyLife.
    Correzioni:
    - deduplica i predicted players usando player_norm;
    - evita doppioni maiuscolo/minuscolo;
    - supporta alias per player con naming diverso;
    - aggiunge colonne debug predicted_player_norm e lookup_keys.
    """
    if "player" not in pred_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    if "winner_name" not in actual_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    # ----------------------------------------------------
    # Predicted players normalizzati
    # ----------------------------------------------------
    pred_players_df = (
        pred_df[
            [
                "player"
            ]
        ]
        .dropna()
        .copy()
    )
    pred_players_df["predicted_player_raw"] = (
        pred_players_df["player"]
        .astype(str)
        .str.strip()
    )
    pred_players_df["player_norm"] = (
        pred_players_df["predicted_player_raw"]
        .apply(
            normalize_player_name
        )
    )
    pred_players_df = pred_players_df[
        pred_players_df["player_norm"] != ""
    ].copy()
    pred_players_df["is_upper_style"] = (
        pred_players_df["predicted_player_raw"]
        .apply(
            lambda x: str(x).upper() == str(x)
        )
    )
    # Tiene una sola riga per player_norm.
    # Preferisce la forma non tutta maiuscola.
    pred_players_df = (
        pred_players_df
        .sort_values(
            [
                "player_norm",
                "is_upper_style",
                "predicted_player_raw"
            ],
            ascending=[
                True,
                True,
                True
            ]
        )
        .drop_duplicates(
            subset=[
                "player_norm"
            ],
            keep="first"
        )
        .reset_index(drop=True)
    )
    # ----------------------------------------------------
    # Actual winners normalizzati
    # ----------------------------------------------------
    actual_wins = build_actual_player_wins(
        actual_df
    )
    if actual_wins.empty:
        return pd.DataFrame(), pd.DataFrame()
    actual_wins = actual_wins.copy()
    actual_wins["player_norm"] = (
        actual_wins["player"]
        .apply(
            normalize_player_name
        )
    )
    # Aggrega eventuali varianti negli actual.
    actual_wins_norm = (
        actual_wins
        .groupby(
            "player_norm",
            dropna=False
        )
        .agg(
            matched_actual_player=("player", "first"),
            wins=("wins", "sum"),
            actual_points=("actual_points", "sum"),
            tournaments_won_matches=(
                "tournaments_won_matches",
                "sum"
            ),
            surfaces=(
                "surfaces",
                lambda x: ", ".join(
                    sorted(
                        set(
                            ", ".join(
                                x.dropna().astype(str)
                            ).split(", ")
                        )
                    )
                )
            ),
            rounds_won=(
                "rounds_won",
                lambda x: ", ".join(
                    sorted(
                        set(
                            ", ".join(
                                x.dropna().astype(str)
                            ).split(", ")
                        )
                    )
                )
            )
        )
        .reset_index()
    )
    rows = []
    for _, pred_row in pred_players_df.iterrows():
        player = pred_row["predicted_player_raw"]
        player_norm = pred_row["player_norm"]
        lookup_keys = get_player_lookup_keys(
            player_norm
        )
        matched = actual_wins_norm[
            actual_wins_norm["player_norm"].isin(
                lookup_keys
            )
        ].copy()
        if not matched.empty:
            matched = matched.sort_values(
                [
                    "actual_points",
                    "wins"
                ],
                ascending=[
                    False,
                    False
                ]
            )
            row = matched.iloc[0].to_dict()
            rows.append(
                {
                    "predicted_player": player,
                    "predicted_player_norm": player_norm,
                    "lookup_keys": ", ".join(lookup_keys),
                    "matched_actual_player": row.get(
                        "matched_actual_player",
                        ""
                    ),
                    "found_in_actuals": True,
                    "wins": row.get(
                        "wins",
                        0
                    ),
                    "actual_points": row.get(
                        "actual_points",
                        0
                    ),
                    "tournaments_won_matches": row.get(
                        "tournaments_won_matches",
                        0
                    ),
                    "surfaces": row.get(
                        "surfaces",
                        ""
                    ),
                    "rounds_won": row.get(
                        "rounds_won",
                        ""
                    ),
                }
            )
        else:
            rows.append(
                {
                    "predicted_player": player,
                    "predicted_player_norm": player_norm,
                    "lookup_keys": ", ".join(lookup_keys),
                    "matched_actual_player": "",
                    "found_in_actuals": False,
                    "wins": 0,
                    "actual_points": 0,
                    "tournaments_won_matches": 0,
                    "surfaces": "",
                    "rounds_won": "",
                }
            )
    match_df = pd.DataFrame(
        rows
    )
    if match_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    match_df["tournaments_won_matches"] = pd.to_numeric(
        match_df["tournaments_won_matches"],
        errors="coerce"
    ).fillna(0).astype(int)
    match_df = match_df.sort_values(
        [
            "found_in_actuals",
            "predicted_player_norm"
        ],
        ascending=[
            False,
            True
        ]
    ).reset_index(drop=True)
    unmatched_df = match_df[
        match_df["found_in_actuals"] == False
    ].copy()
    return match_df, unmatched_df
# ------------------------------------------------------------
# V17.1 - Ex-post evaluation framework
# ------------------------------------------------------------
ROUND_ORDER = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "F": 7, "W": 8}
SLAM_KEYS = {"australianopen", "rolandgarros", "wimbledon", "usopen"}
ATP1000_KEYS = {"indianwells", "miami", "montecarlo", "madrid", "rome", "canada", "cincinnati", "shanghai", "paris"}
ATP500_KEYS = {"rotterdam", "doha", "dubai", "barcelona", "hamburg", "halle", "queens", "washington", "beijing", "tokyo", "vienna", "basel"}
def normalize_round_code(value):
    text = str(value or "").upper().strip().replace("ROUND OF ", "R")
    aliases = {"128": "R128", "64": "R64", "32": "R32", "16": "R16", "QUARTERFINAL": "QF", "QUARTERFINALS": "QF", "SEMIFINAL": "SF", "SEMIFINALS": "SF", "FINAL": "F"}
    return aliases.get(text, text if text in ROUND_ORDER else "")
def infer_tournament_category(tournament_name, actual_tournament_df=None):
    key = normalize_tournament_name(tournament_name)
    if key in SLAM_KEYS: return "GRAND_SLAM"
    if key in ATP1000_KEYS: return "ATP1000"
    if key in ATP500_KEYS: return "ATP500"
    return "ATP250_OR_500"
def minimum_target_round(category):
    return "QF" if category in {"GRAND_SLAM", "ATP1000"} else "SF"
def actual_player_outcome(actual_tournament_df, player_norm):
    if actual_tournament_df is None or actual_tournament_df.empty:
        return {"actual_wins": 0, "actual_losses": 0, "actual_matches_played": 0, "actual_best_round": ""}
    wins_df = actual_tournament_df[actual_tournament_df["winner_norm"] == player_norm].copy()
    losses_df = actual_tournament_df[actual_tournament_df["loser_norm"] == player_norm].copy()
    wins, losses = len(wins_df), len(losses_df)
    best_round = ""
    if not losses_df.empty and "round" in losses_df.columns:
        rounds = [normalize_round_code(x) for x in losses_df["round"].tolist()]
        rounds = [x for x in rounds if x]
        if rounds: best_round = max(rounds, key=lambda x: ROUND_ORDER.get(x, 0))
    elif wins > 0 and "round" in wins_df.columns:
        rounds = [normalize_round_code(x) for x in wins_df["round"].tolist()]
        rounds = [x for x in rounds if x]
        if "F" in rounds:
            best_round = "W"
        elif rounds:
            highest = max(rounds, key=lambda x: ROUND_ORDER.get(x, 0))
            best_round = {"R128":"R64", "R64":"R32", "R32":"R16", "R16":"QF", "QF":"SF", "SF":"F"}.get(highest, highest)
    return {"actual_wins": wins, "actual_losses": losses, "actual_matches_played": wins + losses, "actual_best_round": best_round}
def classify_ex_post(actual_points, expected_points, target_reached):
    ratio = actual_points / expected_points if expected_points > 0 else float("nan")
    if target_reached and ratio >= 1.0: return "Full success"
    if target_reached or ratio >= 0.75: return "Acceptable"
    if ratio >= 0.50: return "Below expectations"
    return "Failure"
# ------------------------------------------------------------
# Prediction vs Actual by Tournament
# ------------------------------------------------------------
def build_prediction_vs_actual_tournament(
    pred_df: pd.DataFrame,
    actual_df: pd.DataFrame
):
    """
    Confronta le previsioni con gli actual TennisMyLife a livello torneo.
    Logica:
    - prende ogni riga del prediction warehouse;
    - usa tournament/year/player/strategy;
    - mappa il nome torneo prediction con il nome torneo TennisMyLife;
    - conta le vittorie reali solo in quel torneo;
    - calcola actual_points = wins * POINTS_PER_WIN;
    - calcola prediction_error = actual_points - expected_points;
    - calcola efficiency_ratio = actual_points / expected_points.
    """
    required_pred_cols = [
        "tournament",
        "year",
        "strategy",
        "player",
        "expected_points"
    ]
    for col in required_pred_cols:
        if col not in pred_df.columns:
            return pd.DataFrame(), pd.DataFrame()
    if "tourney_name" not in actual_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    if "winner_name" not in actual_df.columns:
        return pd.DataFrame(), pd.DataFrame()
    pred_base = pred_df.copy()
    actual_base = actual_df.copy()
    pred_base["expected_points"] = pd.to_numeric(
        pred_base["expected_points"],
        errors="coerce"
    ).fillna(0)
    pred_base["year"] = pd.to_numeric(
        pred_base["year"],
        errors="coerce"
    ).fillna(0).astype(int)
    # --------------------------------------------------------
    # Normalizzazioni
    # --------------------------------------------------------
    pred_base["prediction_tournament_norm"] = (
        pred_base["tournament"]
        .apply(normalize_tournament_name)
    )
    pred_base["player_norm"] = (
        pred_base["player"]
        .apply(normalize_player_name)
    )
    actual_base["actual_tournament_norm"] = (
        actual_base["tourney_name"]
        .apply(normalize_tournament_name)
    )
    actual_base["winner_norm"] = (
        actual_base["winner_name"]
        .apply(normalize_player_name)
    )
    if "loser_name" in actual_base.columns:
        actual_base["loser_norm"] = (
            actual_base["loser_name"]
            .apply(normalize_player_name)
        )
    else:
        actual_base["loser_norm"] = ""
    # --------------------------------------------------------
    # Anno actual
    # --------------------------------------------------------
    actual_year_series = pd.Series(
        pd.NA,
        index=actual_base.index,
        dtype="Float64",
    )
    if "source_year" in actual_base.columns:
        source_year_values = pd.to_numeric(
            actual_base["source_year"],
            errors="coerce",
        )
        actual_year_series = actual_year_series.fillna(source_year_values)
    if "tourney_date" in actual_base.columns:
        date_digits = (
            actual_base["tourney_date"]
            .astype(str)
            .str.replace(r"\D", "", regex=True)
        )
        date_year_values = pd.to_numeric(
            date_digits.str[:4],
            errors="coerce",
        )
        actual_year_series = actual_year_series.fillna(date_year_values)
    actual_base["actual_year"] = (
        pd.to_numeric(actual_year_series, errors="coerce")
        .fillna(0)
        .astype(int)
    )
    # --------------------------------------------------------
    # Aggregate prediction by tournament / strategy / player
    # --------------------------------------------------------
    group_cols = [
        "run_id",
        "tournament",
        "year",
        "surface",
        "strategy",
        "player",
        "prediction_tournament_norm",
        "player_norm"
    ]
    existing_group_cols = [
        c for c in group_cols
        if c in pred_base.columns
    ]
    prediction_summary = (
        pred_base
        .groupby(
            existing_group_cols,
            dropna=False
        )
        .agg(
            expected_points=("expected_points", "sum"),
            selections=("player", "count")
        )
        .reset_index()
    )
    rows = []
    for _, pred_row in prediction_summary.iterrows():
        pred_tournament = pred_row.get("tournament", "")
        pred_tournament_norm = pred_row.get(
            "prediction_tournament_norm",
            ""
        )
        pred_year = int(pred_row.get("year", 0))
        pred_player = pred_row.get("player", "")
        pred_player_norm = pred_row.get("player_norm", "")
        pred_strategy = pred_row.get("strategy", "")
        expected_points = float(pred_row.get("expected_points", 0))
        # ----------------------------------------------------
        # Filtra actual per torneo + anno
        # ----------------------------------------------------
        actual_tournament_df = actual_base[
            actual_base["actual_tournament_norm"]
            == pred_tournament_norm
        ].copy()
        if pred_year > 0 and "actual_year" in actual_tournament_df.columns:
            actual_tournament_df = actual_tournament_df[
                actual_tournament_df["actual_year"] == pred_year
            ].copy()
        # ----------------------------------------------------
        # Calcola wins nel torneo
        # ----------------------------------------------------
        outcome = actual_player_outcome(actual_tournament_df, pred_player_norm)
        wins = int(outcome["actual_wins"])
        losses = int(outcome["actual_losses"])
        matches_played = int(outcome["actual_matches_played"])
        actual_best_round = outcome["actual_best_round"]
        category = infer_tournament_category(pred_tournament, actual_tournament_df)
        target_round = minimum_target_round(category)
        target_reached = ROUND_ORDER.get(actual_best_round, 0) >= ROUND_ORDER.get(target_round, 99)
        actual_points = wins * POINTS_PER_WIN
        prediction_error = actual_points - expected_points
        efficiency_ratio = actual_points / expected_points if expected_points > 0 else float("nan")
        performance_class = classify_ex_post(actual_points, expected_points, target_reached)
        rounds_won = ""
        if wins > 0 and "round" in actual_tournament_df.columns:
            rounds_won = ", ".join(
                sorted(
                    actual_tournament_df.loc[
                        actual_tournament_df["winner_norm"]
                        == pred_player_norm,
                        "round"
                    ]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
        rows.append(
            {
                "run_id": pred_row.get("run_id", ""),
                "tournament": pred_tournament,
                "year": pred_year,
                "surface": pred_row.get("surface", ""),
                "strategy": pred_strategy,
                "player": pred_player,
                "expected_points": round(expected_points, 2),
                "actual_wins": wins,
                "actual_losses": losses,
                "actual_matches_played": matches_played,
                "actual_points": round(actual_points, 2),
                "prediction_error": round(prediction_error, 2),
                "efficiency_ratio": round(efficiency_ratio, 3) if pd.notna(efficiency_ratio) else pd.NA,
                "actual_best_round": actual_best_round,
                "tournament_category": category,
                "minimum_target_round": target_round,
                "minimum_target_reached": bool(target_reached),
                "performance_class": performance_class,
                "rounds_won": rounds_won,
                "matched_actual_tournament": (
                    actual_tournament_df["tourney_name"].iloc[0]
                    if not actual_tournament_df.empty
                    else ""
                ),
                "actual_matches_in_tournament": len(actual_tournament_df),
            }
        )
    detail_df = pd.DataFrame(rows)
    if detail_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    # --------------------------------------------------------
    # Team / Strategy summary
    # --------------------------------------------------------
    summary_df = (
        detail_df
        .groupby(
            [
                "run_id",
                "tournament",
                "year",
                "surface",
                "strategy"
            ],
            dropna=False
        )
        .agg(
            players=("player", "count"),
            expected_points=("expected_points", "sum"),
            actual_points=("actual_points", "sum"),
            actual_wins=("actual_wins", "sum"),
            prediction_error=("prediction_error", "sum"),
            deep_run_hits=("minimum_target_reached", "sum")
        )
        .reset_index()
    )
    summary_df["deep_run_hit_rate"] = summary_df["deep_run_hits"] / summary_df["players"].replace(0, pd.NA)
    summary_df["efficiency_ratio"] = (
        summary_df["actual_points"]
        / summary_df["expected_points"]
    )
    summary_df["efficiency_ratio"] = (
        summary_df["efficiency_ratio"]
        .replace([float("inf")], 0)
        .fillna(0)
    )
    for col in [
        "expected_points",
        "actual_points",
        "prediction_error",
        "efficiency_ratio"
    ]:
        if col in summary_df.columns:
            summary_df[col] = summary_df[col].round(3)
    detail_df = detail_df.sort_values(
        [
            "tournament",
            "strategy",
            "prediction_error"
        ],
        ascending=[True, True, False]
    )
    summary_df = summary_df.sort_values(
        [
            "tournament",
            "efficiency_ratio"
        ],
        ascending=[True, False]
    )
    return detail_df, summary_df
def enrich_prediction_warehouse_with_actuals(
    pred_df: pd.DataFrame,
    tournament_detail_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Arricchisce il Prediction Warehouse con gli actual calcolati
    da build_prediction_vs_actual_tournament().
    Importante:
    - sovrascrive gli actual precedenti quando il backtesting produce un valore;
    - mantiene actual_points = 0 quando il giocatore ha davvero perso senza vittorie;
    - aggiunge actual_matches_in_tournament per distinguere tornei completati
      da tornei non ancora presenti negli actual TennisMyLife.
    """
    if pred_df is None or pred_df.empty:
        return pd.DataFrame()
    if tournament_detail_df is None or tournament_detail_df.empty:
        return pred_df.copy()
    warehouse = pred_df.copy()
    detail = tournament_detail_df.copy()
    # --------------------------------------------------------
    # Normalizzazione colonne chiave
    # --------------------------------------------------------
    if "year" in warehouse.columns:
        warehouse["year"] = pd.to_numeric(
            warehouse["year"],
            errors="coerce"
        ).fillna(0).astype(int)
    if "year" in detail.columns:
        detail["year"] = pd.to_numeric(
            detail["year"],
            errors="coerce"
        ).fillna(0).astype(int)
    # --------------------------------------------------------
    # Chiavi di merge
    # --------------------------------------------------------
    preferred_keys = [
        "run_id",
        "tournament",
        "year",
        "surface",
        "strategy",
        "player"
    ]
    merge_keys = [
        c for c in preferred_keys
        if c in warehouse.columns and c in detail.columns
    ]
    if not merge_keys:
        return warehouse
    # --------------------------------------------------------
    # Colonne calcolate dal backtesting
    # --------------------------------------------------------
    detail_cols = [
        c for c in [
            "actual_points",
            "actual_wins",
            "actual_losses",
            "actual_matches_played",
            "actual_matches_in_tournament",
            "prediction_error",
            "efficiency_ratio",
            "actual_best_round",
            "tournament_category",
            "minimum_target_round",
            "minimum_target_reached",
            "performance_class",
            "rounds_won"
        ]
        if c in detail.columns
    ]
    if not detail_cols:
        return warehouse
    numeric_detail_cols = [
        "actual_points",
        "actual_wins",
        "actual_losses",
        "actual_matches_played",
        "actual_matches_in_tournament",
        "prediction_error",
        "efficiency_ratio"
    ]
    for col in numeric_detail_cols:
        if col in detail.columns:
            detail[col] = pd.to_numeric(
                detail[col],
                errors="coerce"
            )
    detail_small = (
        detail[
            merge_keys + detail_cols
        ]
        .drop_duplicates(
            subset=merge_keys,
            keep="last"
        )
        .copy()
    )
    merged = warehouse.merge(
        detail_small,
        on=merge_keys,
        how="left",
        suffixes=("", "_bt")
    )
    # --------------------------------------------------------
    # Helper: sovrascrive con il valore da backtesting
    # --------------------------------------------------------
    def overwrite_from_backtest(target_col, source_col):
        if source_col not in merged.columns:
            return
        if target_col not in merged.columns:
            merged[target_col] = pd.NA
        mask = merged[source_col].notna()
        merged.loc[
            mask,
            target_col
        ] = merged.loc[
            mask,
            source_col
        ]
    overwrite_from_backtest("actual_points", "actual_points_bt")
    overwrite_from_backtest("actual_wins", "actual_wins_bt")
    overwrite_from_backtest("actual_losses", "actual_losses_bt")
    overwrite_from_backtest("actual_matches_played", "actual_matches_played_bt")
    overwrite_from_backtest("actual_matches_in_tournament", "actual_matches_in_tournament_bt")
    overwrite_from_backtest("prediction_error", "prediction_error_bt")
    overwrite_from_backtest("efficiency_ratio", "efficiency_ratio_bt")
    overwrite_from_backtest("actual_best_round", "actual_best_round_bt")
    overwrite_from_backtest("tournament_category", "tournament_category_bt")
    overwrite_from_backtest("minimum_target_round", "minimum_target_round_bt")
    overwrite_from_backtest("minimum_target_reached", "minimum_target_reached_bt")
    overwrite_from_backtest("performance_class", "performance_class_bt")
    # actual_best_round is already calculated canonically by the backtest.
    # rounds_won can contain multiple values and must never overwrite it.
    # --------------------------------------------------------
    # Pulizia numerica finale
    # --------------------------------------------------------
    numeric_cols = [
        "actual_points",
        "actual_wins",
        "actual_losses",
        "actual_matches_played",
        "actual_matches_in_tournament",
        "prediction_error",
        "efficiency_ratio"
    ]
    for col in numeric_cols:
        if col in merged.columns:
            merged[col] = pd.to_numeric(
                merged[col],
                errors="coerce"
            )
    # --------------------------------------------------------
    # Rimuove colonne tecniche duplicate
    # --------------------------------------------------------
    cols_to_drop = [
        c for c in merged.columns
        if c.endswith("_bt") or c == "rounds_won"
    ]
    merged = merged.drop(
        columns=cols_to_drop,
        errors="ignore"
    )
    return merged
def build_dream_team(
    tournament_df: pd.DataFrame,
    budget=100,
    team_size=8
):
    return pd.DataFrame(), 0
def optimize_team_by_score(
    pool_df,
    score_col,
    budget=100,
    team_size=8
):
    """
    Ottimizza una squadra massimizzando score_col
    rispettando budget e team_size.
    Usa crediti decimali convertiti in decimi:
    13.3 -> 133
    8.2  -> 82
    budget 100 -> 1000
    """
    required_cols = [
        "player",
        "credits",
        score_col
    ]
    missing_cols = [
        c for c in required_cols
        if c not in pool_df.columns
    ]
    if missing_cols:
        return pd.DataFrame(), 0, 0
    work_df = pool_df.copy()
    work_df["credits"] = pd.to_numeric(
        work_df["credits"],
        errors="coerce"
    )
    work_df[score_col] = pd.to_numeric(
        work_df[score_col],
        errors="coerce"
    )
    work_df = work_df.dropna(
        subset=[
            "credits",
            score_col
        ]
    ).copy()
    if len(work_df) < team_size:
        return pd.DataFrame(), 0, 0
    work_df = work_df.reset_index(drop=True)
    budget_int = int(
        round(
            budget * 10
        )
    )
    players = []
    for i, row in work_df.iterrows():
        players.append(
            {
                "idx": i,
                "player": row["player"],
                "credits": float(row["credits"]),
                "cost_int": int(
                    round(
                        float(row["credits"]) * 10
                    )
                ),
                "score": float(row[score_col])
            }
        )
    dp = {
        (0, 0): (
            0.0,
            ()
        )
    }
    for p in players:
        nd = dict(dp)
        for (spent, count), val in dp.items():
            if count >= team_size:
                continue
            new_spent = spent + p["cost_int"]
            if new_spent > budget_int:
                continue
            key = (
                new_spent,
                count + 1
            )
            new_score = val[0] + p["score"]
            new_idxs = val[1] + (
                p["idx"],
            )
            candidate = (
                new_score,
                new_idxs
            )
            if (
                key not in nd
                or
                candidate[0] > nd[key][0]
            ):
                nd[key] = candidate
        dp = nd
    best_score = -1
    best_idxs = ()
    best_spent = 0
    for (spent, count), val in dp.items():
        if count == team_size:
            if val[0] > best_score:
                best_score = val[0]
                best_idxs = val[1]
                best_spent = spent
    if not best_idxs:
        return pd.DataFrame(), 0, 0
    team_df = work_df.iloc[
        list(best_idxs)
    ].copy()
    team_df = team_df.sort_values(
        score_col,
        ascending=False
    ).reset_index(drop=True)
    return (
        team_df,
        round(best_score, 2),
        round(best_spent / 10, 1)
    )
def optimize_expected_team(
    pool_df,
    budget=100,
    team_size=8
):
    team_df, total_points, total_credits = optimize_team_by_score(
        pool_df=pool_df,
        score_col="expected_points",
        budget=budget,
        team_size=team_size
    )
    return team_df, total_points
def build_actual_points_for_pool(
    pool_df,
    actual_df,
    actual_tournament,
    actual_year=None,
    points_per_win=25
):
    """Abbina il ranking ai risultati reali del torneo e calcola i punti."""
    if pool_df is None or pool_df.empty:
        return pd.DataFrame()
    pool = pool_df.copy()
    pool["player_norm"] = pool["player"].apply(normalize_player_name)
    pool["actual_wins"] = 0
    pool["actual_points"] = 0.0
    pool["actual_matches_in_tournament"] = 0
    required_actual_cols = {"tourney_name", "winner_name"}
    if actual_df is None or actual_df.empty:
        return pool
    if not required_actual_cols.issubset(actual_df.columns):
        return pool
    actual = actual_df.copy()
    actual["tourney_norm"] = actual["tourney_name"].apply(
        normalize_tournament_name
    )
    run_tournament_norm = normalize_tournament_name(actual_tournament)
    actual = actual[actual["tourney_norm"] == run_tournament_norm].copy()
    if actual_year is not None and str(actual_year) != "All Years":
        requested_year = pd.to_numeric(actual_year, errors="coerce")
        actual_year_series = pd.Series(
            pd.NA,
            index=actual.index,
            dtype="Float64",
        )
        if "source_year" in actual.columns:
            source_year_values = pd.to_numeric(
                actual["source_year"],
                errors="coerce",
            )
            actual_year_series = actual_year_series.fillna(source_year_values)
        if "tourney_date" in actual.columns:
            date_digits = (
                actual["tourney_date"]
                .astype(str)
                .str.replace(r"\D", "", regex=True)
            )
            date_year_values = pd.to_numeric(
                date_digits.str[:4],
                errors="coerce",
            )
            actual_year_series = actual_year_series.fillna(date_year_values)
        if pd.notna(requested_year):
            actual = actual[
                actual_year_series == int(requested_year)
            ].copy()
    if actual.empty:
        return pool
    actual["winner_norm"] = actual["winner_name"].apply(
        normalize_player_name
    )
    actual = actual[actual["winner_norm"] != ""].copy()
    wins_df = (
        actual.groupby("winner_norm", dropna=False)
        .size()
        .rename("actual_wins")
        .reset_index()
    )
    wins_df["actual_points"] = (
        wins_df["actual_wins"] * float(points_per_win)
    )
    pool = pool.drop(
        columns=["actual_wins", "actual_points"], errors="ignore"
    ).merge(
        wins_df,
        left_on="player_norm",
        right_on="winner_norm",
        how="left"
    )
    pool["actual_wins"] = pool["actual_wins"].fillna(0).astype(int)
    pool["actual_points"] = pool["actual_points"].fillna(0.0).astype(float)
    actual["loser_norm"] = actual.get("loser_name", pd.Series("", index=actual.index)).apply(normalize_player_name)
    category = infer_tournament_category(actual_tournament, actual)
    target_round = minimum_target_round(category)
    outcome_rows = []
    for _, pool_row in pool.iterrows():
        outcome = actual_player_outcome(actual, pool_row["player_norm"])
        best_round = outcome["actual_best_round"]
        target_reached = ROUND_ORDER.get(best_round, 0) >= ROUND_ORDER.get(target_round, 99)
        expected = pd.to_numeric(pool_row.get("expected_points", 0), errors="coerce")
        expected = 0.0 if pd.isna(expected) else float(expected)
        actual_pts = float(pool_row.get("actual_points", 0))
        outcome_rows.append({"actual_best_round": best_round, "tournament_category": category, "minimum_target_round": target_round, "minimum_target_reached": bool(target_reached), "prediction_error": actual_pts - expected, "efficiency_ratio": actual_pts / expected if expected > 0 else pd.NA, "performance_class": classify_ex_post(actual_pts, expected, target_reached)})
    if outcome_rows:
        outcome_df = pd.DataFrame(outcome_rows, index=pool.index)
        for col in outcome_df.columns: pool[col] = outcome_df[col]
    pool["actual_matches_in_tournament"] = len(actual)
    return pool.drop(columns=["winner_norm"], errors="ignore")
# ------------------------------------------------------------
# Tabs principali
# ------------------------------------------------------------
tab_pred, tab_summary, tab_actual, tab_backtest, tab_calibration, tab_dream, tab_ideal = st.tabs(
    [
        "Predictions",
        "Prediction Warehouse",
        "Actual Results",
        "Backtesting",
        "🧪 Calibration Lab",
        "🏆 Dream Team Lab",
        "🏆 Ideal Team Backtest",
    ]
)
# ------------------------------------------------------------
# TAB 1 — Predictions
# ------------------------------------------------------------
with tab_pred:
    st.subheader("Prediction Log")
    prediction_file = st.file_uploader(
        "Upload prediction_log.csv",
        type=["csv"],
        key="pred"
    )
    if prediction_file:
        pred_df = read_prediction_log(prediction_file)
        pred_df = ensure_numeric(
            pred_df,
            [
                "year",
                "budget",
                "team_size",
                "credits",
                "expected_points",
                "value_index",
                "model_rank",
                "players_found",
                "matched",
                "match_rate",
                "q_count",
                "wc_count",
                "ll_count",
            ]
        )
        st.session_state["prediction_log"] = pred_df
        st.success(
            f"{len(pred_df)} prediction rows loaded."
        )
        show_dataframe_diagnostics(
            pred_df,
            "Prediction Log Diagnostics"
        )
        st.markdown("### Preview")
        st.dataframe(
            pred_df,
            use_container_width=True,
            hide_index=True
        )
        required_cols = [
            "run_id",
            "run_timestamp",
            "model_version",
            "tournament",
            "year",
            "surface",
            "strategy",
            "player",
            "credits",
            "expected_points",
            "actual_points",
            "prediction_error",
            "efficiency_ratio",
        ]
        missing_cols = [
            c for c in required_cols
            if c not in pred_df.columns
        ]
        if missing_cols:
            st.warning(
                "Alcune colonne attese non sono presenti nel prediction_log.csv."
            )
            st.write(missing_cols)
        else:
            st.success(
                "Prediction log format looks valid."
            )
# ------------------------------------------------------------
# TAB 2 — Prediction Warehouse
# ------------------------------------------------------------
with tab_summary:
    st.subheader("Prediction Warehouse")
    st.caption(
        "Carica più prediction log scaricati dallo Smash IT Optimizer per creare uno storico centralizzato."
    )
    # ----------------------------------------------------
    # Auto-load warehouse persistente
    # ----------------------------------------------------
    if "prediction_log_master" not in st.session_state:
        master_df = load_prediction_master()
        if not master_df.empty:
            st.session_state[
                "prediction_log_master"
            ] = master_df
    uploaded_logs = st.file_uploader(
        "Upload one or more prediction logs",
        type=["csv"],
        accept_multiple_files=True,
        key="prediction_warehouse"
    )
    # ----------------------------------------------------
    # Visualizza warehouse già esistente
    # ----------------------------------------------------
    if (
        "prediction_log_master" in st.session_state
        and not uploaded_logs
    ):
        master_df = st.session_state[
            "prediction_log_master"
        ]
        with st.expander("DEBUG Warehouse Tournaments"):
            st.write(
                sorted(
                    master_df["tournament"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
        st.success(
            f"{len(master_df)} rows loaded from GitHub."
        )
        run_count = (
            master_df["run_id"].nunique()
            if "run_id" in master_df.columns
            else 0
        )
        tournament_count = (
            master_df["tournament"].nunique()
            if "tournament" in master_df.columns
            else 0
        )
        strategy_count = (
            master_df["strategy"].nunique()
            if "strategy" in master_df.columns
            else 0
        )
        rows_count = len(master_df)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Prediction Runs", run_count)
        with c2:
            st.metric("Tournaments", tournament_count)
        with c3:
            st.metric("Strategies", strategy_count)
        with c4:
            st.metric("Rows", rows_count)
    if uploaded_logs:
        all_logs = []
        master_df = load_prediction_master()
        if (
            not master_df.empty
            and "player_norm" not in master_df.columns
        ):
            master_df["player_norm"] = (
                master_df["player"]
                .apply(normalize_player_name)
            )
        warehouse_changed = False
        for f in uploaded_logs:
            try:
                df = read_prediction_log(f)
                st.write(
                    "FILE:",
                    f.name,
                    "TOURNAMENT:",
                    df["tournament"].iloc[0]
                )
                df["player_norm"] = (
                    df["player"]
                    .apply(normalize_player_name)
                )
                tournament_name = (
                 df["tournament"].iloc[0]
                )
                year = (
                 df["year"].iloc[0]
                )
                already_exists = False
                tournament_name = df["tournament"].iloc[0]
                year = int(
                    pd.to_numeric(
                        df["year"].iloc[0],
                        errors="coerce"
                    )
                )
                already_exists = False
                if not master_df.empty:
                    master_df["year"] = pd.to_numeric(
                        master_df["year"],
                        errors="coerce"
                    ).fillna(0).astype(int)
                    already_exists = len(
                        master_df[
                            (
                                master_df["tournament"] == tournament_name
                            )
                            &
                            (
                                master_df["year"] == year
                            )
                        ]
                    ) > 0
                if already_exists:
                 action = st.radio(
                    f"{tournament_name} {year} già presente",
                    [
                        "Keep Existing",
                        "Replace Existing",
                        "Append Anyway"
                    ],
                  key=f"dup_{tournament_name}"
                    )
                else:
                    action = "Append Anyway"
                if action == "Keep Existing":
                    st.info(
                        "Master non modificato."
                    )
                else:
                    master_df = merge_prediction_log(
                        master_df,
                        df,
                        replace_tournament=(
                            action == "Replace Existing"
                        )
                    )
                    warehouse_changed = True
                df = ensure_numeric(
                    df,
                    [
                        "year",
                        "budget",
                        "team_size",
                        "credits",
                        "expected_points",
                        "value_index",
                        "model_rank",
                        "players_found",
                        "matched",
                        "match_rate",
                        "q_count",
                        "wc_count",
                        "ll_count",
                    ]
                )
                df["source_file"] = f.name
                all_logs.append(df)
            except Exception as e:
                st.error(
                    f"Errore caricamento {f.name}"
                )
                st.exception(e)
        if warehouse_changed:
            save_prediction_master(
                master_df
            )
            st.session_state[
                "prediction_log_master"
            ] = master_df
            if "prediction_log_master_enriched" in st.session_state:
                del st.session_state[
                    "prediction_log_master_enriched"
                ]
            st.success(
                f"Warehouse salvato su GitHub "
                f"({len(master_df)} rows)"
            )
        else:
            st.info(
                "Nessuna modifica da salvare su GitHub."
            )
        st.write(
            "TORNEI MASTER IN MEMORIA:"
            )
        st.write(
            sorted(
                master_df["tournament"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
        )
        if all_logs:
            st.session_state[
                "prediction_log_master"
            ] = master_df
            # ----------------------------------------------------
            # KPI
            # ----------------------------------------------------
            run_count = (
                master_df["run_id"].nunique()
                if "run_id" in master_df.columns
                else 0
            )
            tournament_count = (
                master_df["tournament"].nunique()
                if "tournament" in master_df.columns
                else 0
            )
            strategy_count = (
                master_df["strategy"].nunique()
                if "strategy" in master_df.columns
                else 0
            )
            rows_count = len(master_df)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.metric("Prediction Runs", run_count)
            with c2:
                st.metric("Tournaments", tournament_count)
            with c3:
                st.metric("Strategies", strategy_count)
            with c4:
                st.metric("Rows", rows_count)
            # ----------------------------------------------------
            # Tournament Summary
            # ----------------------------------------------------
            st.markdown("### Tournament Summary")
            summary_df = (
                master_df
                .groupby(
                    [
                        "run_id",
                        "tournament",
                        "year",
                        "surface",
                        "strategy",
                        "model_version"
                    ],
                    dropna=False
                )
                .agg(
                    players=("player", "count"),
                    total_expected_points=("expected_points", "sum"),
                    total_credits=("credits", "sum")
                )
                .reset_index()
            )
            summary_df = summary_df.sort_values(
                [
                    "year",
                    "tournament",
                    "strategy"
                ],
                ascending=[False, True, True]
            )
            st.dataframe(
                summary_df,
                use_container_width=True,
                hide_index=True
            )
            # ----------------------------------------------------
            # Most Selected Players Overall
            # ----------------------------------------------------
            st.markdown("### Most Selected Players Overall")
            strategy_options = (
                ["All Strategies"]
                + sorted(master_df["strategy"].dropna().unique().tolist())
                if "strategy" in master_df.columns
                else ["All Strategies"]
            )
            selected_strategy_filter = st.selectbox(
                "Filter by strategy",
                strategy_options,
                key="most_selected_strategy_filter"
            )
            if selected_strategy_filter != "All Strategies":
                player_base_df = master_df[
                    master_df["strategy"] == selected_strategy_filter
                ].copy()
            else:
                player_base_df = master_df.copy()
            if not player_base_df.empty:
                player_summary = (
                    player_base_df
                    .groupby("player", dropna=False)
                    .agg(
                        selections=("player", "count"),
                        tournaments_selected=("tournament", "nunique"),
                        strategies_selected=("strategy", "nunique"),
                        avg_expected_points=("expected_points", "mean"),
                        total_expected_points=("expected_points", "sum"),
                        max_expected_points=("expected_points", "max"),
                        avg_credits=("credits", "mean"),
                        min_credits=("credits", "min"),
                        max_credits=("credits", "max"),
                    )
                    .reset_index()
                )
                player_summary["selection_share_pct"] = (
                    player_summary["selections"]
                    / len(player_base_df)
                    * 100
                )
                player_summary = player_summary.sort_values(
                    [
                        "selections",
                        "total_expected_points"
                    ],
                    ascending=[False, False]
                )
                for col in [
                    "avg_expected_points",
                    "total_expected_points",
                    "max_expected_points",
                    "avg_credits",
                    "min_credits",
                    "max_credits",
                    "selection_share_pct",
                ]:
                    if col in player_summary.columns:
                        player_summary[col] = player_summary[col].round(2)
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric(
                        "Unique Players",
                        player_summary["player"].nunique()
                    )
                with c2:
                    top_player = (
                        player_summary.iloc[0]["player"]
                        if len(player_summary) > 0
                        else "-"
                    )
                    st.metric(
                        "Most Selected",
                        top_player
                    )
                with c3:
                    top_selections = (
                        int(player_summary.iloc[0]["selections"])
                        if len(player_summary) > 0
                        else 0
                    )
                    st.metric(
                        "Top Selections",
                        top_selections
                    )
                st.dataframe(
                    player_summary,
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "⬇️ Download most_selected_players.csv",
                    dataframe_to_csv_bytes(player_summary),
                    file_name="most_selected_players.csv",
                    mime="text/csv",
                    key="download_most_selected_players"
                )
            else:
                st.info("No player data available for the selected strategy.")
            # ----------------------------------------------------
            # Strategy Snapshot
            # ----------------------------------------------------
            st.markdown("### Strategy Snapshot")
            strategy_summary = (
                master_df
                .groupby("strategy", dropna=False)
                .agg(
                    selections=("player", "count"),
                    avg_expected_points=("expected_points", "mean"),
                    total_expected_points=("expected_points", "sum"),
                    avg_credits=("credits", "mean"),
                    total_credits=("credits", "sum"),
                )
                .reset_index()
            )
            strategy_summary = strategy_summary.sort_values(
                "total_expected_points",
                ascending=False
            )
            for col in [
                "avg_expected_points",
                "total_expected_points",
                "avg_credits",
                "total_credits",
            ]:
                if col in strategy_summary.columns:
                    strategy_summary[col] = strategy_summary[col].round(2)
            st.dataframe(
                strategy_summary,
                use_container_width=True,
                hide_index=True
            )
            # ----------------------------------------------------
            # Full Warehouse
            # ----------------------------------------------------
            st.markdown("### Full Prediction Warehouse")
            display_master_df = master_df
            st.dataframe(
                display_master_df,
                use_container_width=True,
                hide_index=True
            )
            # ----------------------------------------------------
            # Download Warehouse
            # ----------------------------------------------------
            st.download_button(
                "⬇️ Download prediction_warehouse.csv",
                dataframe_to_csv_bytes(
                    display_master_df
                ),
                file_name="prediction_warehouse.csv",
                mime="text/csv",
                key="warehouse_download"
            )
# ------------------------------------------------------------
# TAB 3 — Actual Results
# ------------------------------------------------------------
# ----------------------------------------------------
# Auto-load actual results persistenti
# ----------------------------------------------------
if "actual_results" not in st.session_state:
    actual_master = load_actual_master()
    if not actual_master.empty:
        st.session_state[
            "actual_results"
        ] = actual_master
with tab_actual:
    st.subheader("Actual Results")
    source_mode = st.radio(
        "Source",
        [
            "TennisMyLife Dynamic",
            "Manual CSV Upload"
        ],
        horizontal=True,
        key="actual_source_mode"
    )
    if source_mode == "TennisMyLife Dynamic":
        st.caption(
            "Scarica automaticamente i dati ATP annuali da TennisMyLife usando il catalogo dinamico."
        )
        warehouse_years = get_years_from_prediction_data()
        if warehouse_years:
            st.success(
                f"Anni rilevati dal Prediction Warehouse: {warehouse_years}"
            )
            default_years = warehouse_years
        else:
            st.info(
                "Nessun anno rilevato dal Prediction Warehouse. Seleziona manualmente la stagione."
            )
            default_years = [2026]
        selectable_years = list(range(max(pd.Timestamp.today().year, max(warehouse_years, default=2026)), 2019, -1))
        selected_years = st.multiselect(
            "Season years to load",
            selectable_years,
            default=[
                y for y in default_years
                if y in selectable_years
            ],
            key="tml_dynamic_years"
        )
        show_catalog = st.checkbox(
            "Show TennisMyLife catalog",
            value=False,
            key="show_tml_catalog"
        )
        if st.button(
            "Carica i risultati aggiornati da TennisMyLife",
            key="load_tml_dynamic"
        ):
            if not selected_years:
                st.warning("Seleziona almeno un anno.")
            else:
                try:
                    with st.spinner("Loading TennisMyLife catalog..."):
                        catalog_df = fetch_tml_catalog()
                    if show_catalog:
                        st.markdown("### TennisMyLife Catalog")
                        st.dataframe(
                            catalog_df,
                            use_container_width=True,
                            hide_index=True
                        )
                    loaded_actuals = []
                    load_report = []
                    for y in selected_years:
                        url, file_name = find_tml_season_url(
                            catalog_df,
                            y
                        )
                        if not url:
                            load_report.append(
                                {
                                    "year": y,
                                    "file": "",
                                    "status": "not found",
                                    "rows": 0,
                                }
                            )
                            continue
                        try:
                            with st.spinner(f"Loading TennisMyLife {file_name}..."):
                                year_df = download_tml_csv_from_url(url)
                        except Exception as exc:
                            load_report.append({
                                "year": y,
                                "file": file_name,
                                "status": f"download error: {exc}",
                                "rows": 0,
                            })
                            continue
                        if year_df is None or year_df.empty:
                            load_report.append({
                                "year": y,
                                "file": file_name,
                                "status": "empty",
                                "rows": 0,
                            })
                            continue
                        year_df["source_year"] = y
                        year_df["source_file"] = file_name
                        year_df["source_url"] = url
                        loaded_actuals.append(year_df)
                        load_report.append(
                            {
                                "year": y,
                                "file": file_name,
                                "status": "loaded",
                                "rows": len(year_df),
                            }
                        )
                    # --------------------------------------------------------
                    # Caricamento risultati ATP ongoing
                    # --------------------------------------------------------
                    ongoing_url, ongoing_file_name = find_tml_ongoing_url(
                        catalog_df
                    )
                    if ongoing_url:
                        try:
                            with st.spinner(
                                f"Loading TennisMyLife {ongoing_file_name}..."
                            ):
                                ongoing_df = download_tml_csv_from_url(
                                    ongoing_url
                                )
                            if ongoing_df is not None and not ongoing_df.empty:
                                ongoing_df = ongoing_df.copy()
                                if "tourney_date" in ongoing_df.columns:
                                    ongoing_date_digits = (
                                        ongoing_df["tourney_date"]
                                        .astype(str)
                                        .str.replace(r"\D", "", regex=True)
                                    )
                                    ongoing_df["source_year"] = pd.to_numeric(
                                        ongoing_date_digits.str[:4],
                                        errors="coerce",
                                    )
                                else:
                                    ongoing_df["source_year"] = (
                                        pd.Timestamp.today().year
                                    )
                                selected_year_values = [
                                    int(year_value)
                                    for year_value in selected_years
                                ]
                                ongoing_df = ongoing_df[
                                    pd.to_numeric(
                                        ongoing_df["source_year"],
                                        errors="coerce",
                                    ).isin(selected_year_values)
                                ].copy()
                                ongoing_df["source_file"] = ongoing_file_name
                                ongoing_df["source_url"] = ongoing_url
                                if not ongoing_df.empty:
                                    loaded_actuals.append(ongoing_df)
                                    ongoing_years = sorted(
                                        ongoing_df["source_year"]
                                        .dropna()
                                        .astype(int)
                                        .unique()
                                        .tolist()
                                    )
                                    load_report.append(
                                        {
                                            "year": "/".join(
                                                map(str, ongoing_years)
                                            ),
                                            "file": ongoing_file_name,
                                            "status": "ongoing loaded",
                                            "rows": len(ongoing_df),
                                        }
                                    )
                        except Exception as exc:
                            load_report.append(
                                {
                                    "year": "",
                                    "file": (
                                        ongoing_file_name
                                        or "ongoing_tourneys.csv"
                                    ),
                                    "status": f"ongoing error: {exc}",
                                    "rows": 0,
                                }
                            )
                    else:
                        load_report.append(
                            {
                                "year": "",
                                "file": "ongoing_tourneys.csv",
                                "status": "ongoing not found",
                                "rows": 0,
                            }
                        )
                    if not loaded_actuals:
                        st.warning(
                        "No TennisMyLife seasons were loaded."
                        )
                        st.stop()
                    actual_df = pd.concat(
                        loaded_actuals,
                        ignore_index=True
                    )
                    actual_master = load_actual_master()
                    actual_master = merge_actual_results(
                        actual_master,
                        actual_df
                    )
                    save_actual_master(
                        actual_master
                    )
                    st.session_state[
                        "actual_results"
                    ] = actual_master
                    st.success(
                            f"{len(actual_df)} actual match rows loaded from TennisMyLife."
                        )
                    st.markdown("### Load Report")
                    st.dataframe(
                        pd.DataFrame(load_report),
                        use_container_width=True,
                        hide_index=True
                    )
                    show_dataframe_diagnostics(
                        actual_df,
                        "TennisMyLife Dynamic Data Diagnostics"
                    )
                    st.markdown("### Preview")
                    st.dataframe(
                        actual_df.head(50),
                        use_container_width=True,
                        hide_index=True
                    )
                except Exception as e:
                    st.error(
                        "Errore durante il caricamento dinamico dei dati TennisMyLife."
                    )
                    st.exception(e)
    else:
        st.caption(
            "Modalità fallback: carica manualmente un CSV TennisMyLife."
        )
        actual_file = st.file_uploader(
            "Upload TennisMyLife CSV",
            type=["csv"],
            key="actual"
        )
        if actual_file:
            actual_df = read_tennismylife_csv(actual_file)
            actual_master = load_actual_master()
            actual_master = merge_actual_results(
                actual_master,
                actual_df
            )
            save_actual_master(
                actual_master
            )
            st.session_state[
                "actual_results"
            ] = actual_master
            st.success(
                f"{len(actual_df)} match rows loaded."
            )
            show_dataframe_diagnostics(
                actual_df,
                "TennisMyLife CSV Diagnostics"
            )
            st.markdown("### Preview")
            st.dataframe(
                actual_df.head(50),
                use_container_width=True,
                hide_index=True
            )
    # --------------------------------------------------------
    # Actual Results Analysis
    # --------------------------------------------------------
    if "actual_results" in st.session_state:
        actual_df = st.session_state["actual_results"]
        expected_tml_cols = [
            "tourney_name",
            "tourney_date",
            "winner_name",
            "loser_name",
            "round",
            "score",
        ]
        available_tml_cols = [
            c for c in expected_tml_cols
            if c in actual_df.columns
        ]
        missing_tml_cols = [
            c for c in expected_tml_cols
            if c not in actual_df.columns
        ]
        st.markdown("### TennisMyLife Column Check")
        if available_tml_cols:
            st.success(
                "Relevant TennisMyLife columns found:"
            )
            st.write(available_tml_cols)
        if missing_tml_cols:
            st.warning(
                "Some expected TennisMyLife columns were not found:"
            )
            st.write(missing_tml_cols)
        # ----------------------------------------------------
        # Filters
        # ----------------------------------------------------
        st.markdown("### Actual Results Filters")
        if "tourney_name" in actual_df.columns:
            tournament_options = (
                ["All Tournaments"]
                + sorted(
                    actual_df["tourney_name"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
        else:
            tournament_options = ["All Tournaments"]
        selected_actual_tournament = st.selectbox(
            "Filter by tournament",
            tournament_options,
            key="actual_tournament_filter"
        )
        filtered_actual_df = filter_actuals_by_tournament(
            actual_df,
            selected_actual_tournament
        )
        player_search = st.text_input(
            "Search player in actual winners",
            value="",
            key="actual_player_search"
        )
        # ----------------------------------------------------
        # Tournament Summary
        # ----------------------------------------------------
        tournament_summary = build_actual_tournament_summary(
            filtered_actual_df
        )
        if not tournament_summary.empty:
            st.markdown("### Actual Tournament Summary")
            st.dataframe(
                tournament_summary,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download actual_tournament_summary.csv",
                dataframe_to_csv_bytes(tournament_summary),
                file_name="actual_tournament_summary.csv",
                mime="text/csv",
                key="download_actual_tournament_summary"
            )
        # ----------------------------------------------------
        # Actual Player Wins
        # ----------------------------------------------------
        player_wins = build_actual_player_wins(
            filtered_actual_df
        )
        if not player_wins.empty:
            if player_search.strip():
                player_wins = player_wins[
                    player_wins["player"]
                    .astype(str)
                    .str.contains(
                        player_search.strip(),
                        case=False,
                        na=False
                    )
                ].copy()
            st.markdown("### Actual Player Wins")
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(
                    "Players with wins",
                    player_wins["player"].nunique()
                )
            with c2:
                total_wins = int(player_wins["wins"].sum()) if "wins" in player_wins.columns else 0
                st.metric(
                    "Total wins",
                    total_wins
                )
            with c3:
                total_actual_points = int(player_wins["actual_points"].sum()) if "actual_points" in player_wins.columns else 0
                st.metric(
                    "Total actual points",
                    total_actual_points
                )
            st.dataframe(
                player_wins,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download actual_player_wins.csv",
                dataframe_to_csv_bytes(player_wins),
                file_name="actual_player_wins.csv",
                mime="text/csv",
                key="download_actual_player_wins"
            )
FEATURE_COLUMNS = [
    "elo_win_probability",
    "selected_surface_elo",
    "overall_elo",
    "peak_elo",
    "recent_form",
    "surface_form_60d",
    "same_surface_ratio_60d",
    "fatigue_load",
    "minutes_30d",
    "service_dominance",
    "return_dominance",
    "qualifier_momentum_raw",
    "local_home_raw",
    "value_index",
    "credits",
    "matches_in_db",
    "expected_points",
]
def elo_to_win_probability(
    elo_value,
    reference_elo=2000
):
    """
    Trasforma Elo in probabilità di vittoria
    rispetto ad un giocatore di riferimento.
    2000 è una buona baseline ATP.
    """
    try:
        elo_diff = (
            float(elo_value)
            - float(reference_elo)
        )
        return 1 / (
            1 + 10 ** (-elo_diff / 400)
        )
    except Exception:
        return None
def build_feature_correlation_report(
    training_df
):
    rows = []
    for feat in FEATURE_COLUMNS:
        if feat not in training_df.columns:
            continue
        try:
            subset = training_df[
                [
                    feat,
                    "actual_points"
                ]
            ].copy()
            subset = subset.apply(
                pd.to_numeric,
                errors="coerce"
            )
            subset = subset.dropna()
            if len(subset) < 10:
                continue
            corr = (
                subset.corr()
                .iloc[0,1]
            )
            rows.append(
                {
                    "feature": feat,
                    "correlation": round(
                        corr,
                        4
                    ),
                    "abs_corr": round(
                        abs(corr),
                        4
                    )
                }
            )
        except Exception:
            pass
    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values(
            "abs_corr",
            ascending=False
        )
        .reset_index(drop=True)
    )
# ------------------------------------------------------------
# TAB 4 — Backtesting
# ------------------------------------------------------------
with tab_backtest:
    st.subheader("Backtesting")
    pred_ready = (
        "prediction_log" in st.session_state
        or "prediction_log_master" in st.session_state
    )
    actual_ready = "actual_results" in st.session_state
    c1, c2 = st.columns(2)
    with c1:
        if pred_ready:
            st.success("Prediction log loaded")
        else:
            st.info("Prediction log not loaded yet")
    with c2:
        if actual_ready:
            st.success("Actual results loaded")
        else:
            st.info("Actual results not loaded yet")
    if not pred_ready or not actual_ready:
        st.info(
            "Upload prediction logs and load TennisMyLife actual results to enable backtesting."
        )
    else:
        if "prediction_log_master" in st.session_state:
            pred_df = st.session_state["prediction_log_master"]
        else:
            pred_df = st.session_state["prediction_log"]
        actual_df = st.session_state["actual_results"]
        # ----------------------------------------------------
        # Tournament Mapping
        # ----------------------------------------------------
        st.markdown("### Tournament Mapping")
        with st.expander("DEBUG Tournament Names"):
            st.write("Prediction tournaments:")
            st.write(
                sorted(
                    pred_df["tournament"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
            st.write("Actual tournaments:")
            st.write(
                sorted(
                    actual_df["tourney_name"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
        mapping_df = build_tournament_mapping(
            pred_df,
            actual_df
        )
        st.dataframe(
            mapping_df,
            use_container_width=True,
            hide_index=True
        )
        if "matched_count" in mapping_df.columns:
            unmatched = mapping_df[
                mapping_df["matched_count"] == 0
            ].copy()
            if not unmatched.empty:
                st.warning(
                    "Some prediction tournaments were not matched with TennisMyLife tournament names."
                )
                st.dataframe(
                    unmatched,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success(
                    "All prediction tournaments have at least one TennisMyLife match."
                )
        # ----------------------------------------------------
        # Predicted Players vs Actual Winners
        # ----------------------------------------------------
        st.markdown("### Predicted Players vs Actual Winners")
        player_match_df, unmatched_players_df = build_predicted_players_actual_match(
            pred_df,
            actual_df
        )
        # ----------------------------------------------------
        # FORCE CLEAN PLAYER MATCH REPORT
        # ----------------------------------------------------
        if not player_match_df.empty:
            # Se la funzione non ha ancora prodotto player_norm,
            # lo creiamo qui comunque.
            if "predicted_player_norm" not in player_match_df.columns:
                player_match_df["predicted_player_norm"] = (
                    player_match_df["predicted_player"]
                    .apply(
                        normalize_player_name
                    )
                )
            # Se manca lookup_keys, lo creiamo qui.
            if "lookup_keys" not in player_match_df.columns:
                player_match_df["lookup_keys"] = (
                    player_match_df["predicted_player_norm"]
                    .apply(
                        lambda x: ", ".join(
                            get_player_lookup_keys(x)
                        )
                    )
                )
            # Flag per preferire la forma non tutta maiuscola.
            player_match_df["is_upper_style"] = (
                player_match_df["predicted_player"]
                .astype(str)
                .apply(
                    lambda x: x.upper() == x
                )
            )
            # Deduplica definitiva su predicted_player_norm.
            # Esempio: DANIIL MEDVEDEV e Daniil Medvedev diventano una sola riga.
            player_match_df = (
                player_match_df
                .sort_values(
                    [
                        "predicted_player_norm",
                        "is_upper_style",
                        "predicted_player"
                    ],
                    ascending=[
                        True,
                        True,
                        True
                    ]
                )
                .drop_duplicates(
                    subset=[
                        "predicted_player_norm"
                    ],
                    keep="first"
                )
                .drop(
                    columns=[
                        "is_upper_style"
                    ],
                    errors="ignore"
                )
                .reset_index(drop=True)
            )
            unmatched_players_df = player_match_df[
                player_match_df["found_in_actuals"] == False
            ].copy()
        if not player_match_df.empty:
            total_predicted_players = player_match_df[
                "predicted_player_norm"
            ].nunique()
            matched_players = player_match_df.loc[
                player_match_df["found_in_actuals"] == True,
                "predicted_player_norm"
            ].nunique()
            player_match_rate = (
                matched_players / total_predicted_players * 100
                if total_predicted_players > 0
                else 0
            )
            p1, p2, p3 = st.columns(3)
            with p1:
                st.metric(
                    "Predicted Players",
                    total_predicted_players
                )
            with p2:
                st.metric(
                    "Found in Actuals",
                    matched_players
                )
            with p3:
                st.metric(
                    "Player Match Rate",
                    f"{player_match_rate:.1f}%"
                )
            st.dataframe(
                player_match_df,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download predicted_players_actual_match.csv",
                dataframe_to_csv_bytes(player_match_df),
                file_name="predicted_players_actual_match.csv",
                mime="text/csv",
                key="download_predicted_players_actual_match"
            )
            if not unmatched_players_df.empty:
                st.warning(
                    "Some predicted players were not found in actual TennisMyLife winners."
                )
                st.dataframe(
                    unmatched_players_df,
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "⬇️ Download unmatched_predicted_players.csv",
                    dataframe_to_csv_bytes(unmatched_players_df),
                    file_name="unmatched_predicted_players.csv",
                    mime="text/csv",
                    key="download_unmatched_predicted_players"
                )
            else:
                st.success(
                    "All predicted players were found in actual TennisMyLife winners."
                )
        else:
            st.info(
                "Player matching is not available. Check prediction data and actual data columns."
            )
        # ----------------------------------------------------
        # Prediction vs Actual Global
        # ----------------------------------------------------
        st.markdown(
            "### Prediction vs Actual Global"
        )
        prediction_actual_df = (
            build_prediction_vs_actual_global(
                pred_df,
                actual_df
            )
        )
        if not prediction_actual_df.empty:
            # -----------------------------------
            # KPI Summary
            # -----------------------------------
            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(
                    "Players Compared",
                    len(prediction_actual_df)
                )
            with c2:
                st.metric(
                    "Average Efficiency",
                    round(
                        prediction_actual_df[
                            "efficiency_ratio"
                        ].mean(),
                        2
                    )
                )
            with c3:
                st.metric(
                    "Total Prediction Error",
                    round(
                        prediction_actual_df[
                            "prediction_error"
                        ].sum(),
                        1
                    )
                )
            # -----------------------------------
            # Detail Table
            # -----------------------------------
            st.dataframe(
                prediction_actual_df,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download prediction_vs_actual_global.csv",
                dataframe_to_csv_bytes(
                    prediction_actual_df
                ),
                file_name="prediction_vs_actual_global.csv",
                mime="text/csv",
                key="download_prediction_vs_actual_global"
                )
        # ----------------------------------------------------
        # Prediction vs Actual by Tournament
        # ----------------------------------------------------
        st.markdown("### Prediction vs Actual by Tournament")
        tournament_detail_df, tournament_summary_df = (
            build_prediction_vs_actual_tournament(
                pred_df,
                actual_df
            )
        )
        # ----------------------------------------------------
        # Enriched Prediction Warehouse
        # ----------------------------------------------------
        enriched_prediction_warehouse = (
            enrich_prediction_warehouse_with_actuals(
                pred_df,
                tournament_detail_df
            )
        )
        st.session_state[
            "prediction_log_master_enriched"
        ] = enriched_prediction_warehouse
        if not tournament_detail_df.empty:
            # -----------------------------------------------
            # Strategy / Tournament Summary
            # -----------------------------------------------
            st.markdown("#### Strategy Summary")
            st.dataframe(
                tournament_summary_df,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download prediction_vs_actual_tournament_summary.csv",
                dataframe_to_csv_bytes(
                    tournament_summary_df
                ),
                file_name="prediction_vs_actual_tournament_summary.csv",
                mime="text/csv",
                key="download_prediction_vs_actual_tournament_summary"
            )
            # -----------------------------------------------
            # KPI
            # -----------------------------------------------
            k1, k2, k3 = st.columns(3)
            with k1:
                st.metric(
                    "Tournament Rows",
                    len(tournament_detail_df)
                )
            with k2:
                avg_efficiency = (
                    tournament_summary_df["efficiency_ratio"].mean()
                    if "efficiency_ratio" in tournament_summary_df.columns
                    else 0
                )
                st.metric(
                    "Avg Team Efficiency",
                    round(avg_efficiency, 3)
                )
            with k3:
                total_error = (
                    tournament_summary_df["prediction_error"].sum()
                    if "prediction_error" in tournament_summary_df.columns
                    else 0
                )
                st.metric(
                    "Total Team Error",
                    round(total_error, 2)
                )
            # -----------------------------------------------
            # Enriched Full Prediction Warehouse
            # -----------------------------------------------
            st.markdown("#### Enriched Full Prediction Warehouse")
            if (
                "prediction_log_master_enriched" in st.session_state
                and not st.session_state["prediction_log_master_enriched"].empty
            ):
                enriched_preview_df = st.session_state[
                    "prediction_log_master_enriched"
                ]
                st.dataframe(
                    enriched_preview_df,
                    use_container_width=True,
                    hide_index=True
                )
                st.download_button(
                    "⬇️ Download enriched_prediction_warehouse.csv",
                    dataframe_to_csv_bytes(
                        enriched_preview_df
                    ),
                    file_name="enriched_prediction_warehouse.csv",
                    mime="text/csv",
                    key="download_enriched_prediction_warehouse"
                )
            # -----------------------------------------------
            # Filters
            # -----------------------------------------------
            st.markdown("#### Player Detail")
            tournament_options = (
                ["All Tournaments"]
                + sorted(
                    tournament_detail_df["tournament"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
            selected_bt_tournament = st.selectbox(
                "Filter tournament",
                tournament_options,
                key="bt_tournament_filter"
            )
            available_bt_years = sorted(
                pd.to_numeric(tournament_detail_df["year"], errors="coerce")
                .dropna().astype(int).unique().tolist(), reverse=True
            )
            selected_bt_year = st.selectbox(
                "Filter season",
                ["All Years"] + available_bt_years,
                key="bt_year_filter"
            )
            strategy_options = (
                ["All Strategies"]
                + sorted(
                    tournament_detail_df["strategy"]
                    .dropna()
                    .astype(str)
                    .unique()
                    .tolist()
                )
            )
            selected_bt_strategy = st.selectbox(
                "Filter strategy",
                strategy_options,
                key="bt_strategy_filter"
            )
            filtered_tournament_detail = tournament_detail_df.copy()
            if selected_bt_tournament != "All Tournaments":
                filtered_tournament_detail = filtered_tournament_detail[
                    filtered_tournament_detail["tournament"]
                    == selected_bt_tournament
                ].copy()
            if selected_bt_year != "All Years":
                filtered_tournament_detail = filtered_tournament_detail[
                    pd.to_numeric(filtered_tournament_detail["year"], errors="coerce")
                    == selected_bt_year
                ].copy()
            if selected_bt_strategy != "All Strategies":
                filtered_tournament_detail = filtered_tournament_detail[
                    filtered_tournament_detail["strategy"]
                    == selected_bt_strategy
                ].copy()
            st.dataframe(
                filtered_tournament_detail,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download prediction_vs_actual_tournament_detail.csv",
                dataframe_to_csv_bytes(
                    tournament_detail_df
                ),
                file_name="prediction_vs_actual_tournament_detail.csv",
                mime="text/csv",
                key="download_prediction_vs_actual_tournament_detail"
            )
        else:
            st.info(
                "Prediction vs Actual by Tournament is not available. Check tournament mapping and required columns."
            )
        # ----------------------------------------------------
        # Loaded Data Summary
        # ----------------------------------------------------
        st.markdown("### Loaded Data Summary")
        s1, s2 = st.columns(2)
        with s1:
            st.metric(
                "Prediction rows",
                len(pred_df)
            )
        with s2:
            st.metric(
                "Actual match rows",
                len(actual_df)
            )
# ------------------------------------------------------------
# TAB 5 — Calibration Lab
# ------------------------------------------------------------
with tab_calibration:
    st.subheader("Calibration and Double-Counting Lab")
    if "prediction_log_master_enriched" not in st.session_state:
        st.info("Esegui prima il Backtesting.")
    else:
        training_df = (
            st.session_state["prediction_log_master_enriched"]
            .copy()
        )
        # ----------------------------
        # Clean dataset
        # ----------------------------
        if "actual_matches_in_tournament" in training_df.columns:
            training_df["actual_matches_in_tournament"] = pd.to_numeric(
                training_df["actual_matches_in_tournament"],
                errors="coerce"
            ).fillna(0)
            training_df = training_df[
                training_df["actual_matches_in_tournament"] > 0
            ].copy()
        else:
            st.warning(
                "La colonna actual_matches_in_tournament non è disponibile. "
                "Esegui prima il Backtesting con la nuova funzione di enrichment."
            )
            st.stop()
        if "actual_points" not in training_df.columns:
            st.warning(
                "La colonna actual_points non è disponibile. "
                "Esegui prima il Backtesting."
            )
            st.stop()
        training_df["actual_points"] = pd.to_numeric(
            training_df["actual_points"],
            errors="coerce"
        )
        training_df = training_df[
            training_df["actual_points"].notna()
        ].copy()
        if "selected_surface_elo" in training_df.columns:
            training_df["elo_win_probability"] = (
                training_df["selected_surface_elo"]
                .apply(
                    lambda x: elo_to_win_probability(
                        x,
                        reference_elo=2000
                    )
                )
            )
        if len(training_df) == 0:
            st.warning(
                "No calibrated rows available. Run backtesting first."
            )
            st.stop()
        # ----------------------------
        # KPI before strategy filter
        # ----------------------------
        c1, c2 = st.columns(2)
        with c1:
            st.metric(
                "Training Rows before strategy filter",
                len(training_df)
            )
        with c2:
            st.metric(
                "Unique Players before strategy filter",
                training_df["player"].nunique()
                if "player" in training_df.columns
                else 0
            )
        if "tournament" in training_df.columns:
            completed_tournaments = (
                training_df["tournament"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
            st.caption(
                "Tournaments included in calibration: "
                + ", ".join(sorted(completed_tournaments))
            )
        # ----------------------------
        # Strategy filter
        # ----------------------------
        if "strategy" in training_df.columns:
            training_df = training_df[
                training_df["strategy"]
                == "1. Optimized Team"
            ].copy()
            st.caption(
                "Calibration is based only on 1. Optimized Team and is selection-biased. Use ranking_completo.csv for full-field analysis."
            )
        if len(training_df) == 0:
            st.warning(
                "No rows available after strategy filter."
            )
            st.stop()
        # ----------------------------
        # KPI after strategy filter
        # ----------------------------
        c3, c4 = st.columns(2)
        with c3:
            st.metric(
                "Training Rows after strategy filter",
                len(training_df)
            )
        with c4:
            st.metric(
                "Unique Players after strategy filter",
                training_df["player"].nunique()
                if "player" in training_df.columns
                else 0
            )
        # ----------------------------
        # Correlation
        # ----------------------------
        corr_df = build_feature_correlation_report(training_df)
        st.markdown("### Feature Correlation")
        if corr_df.empty:
            st.warning("Dataset troppo piccolo.")
        else:
            st.dataframe(
                corr_df,
                use_container_width=True,
                hide_index=True
            )
            st.markdown("### Top Predictors")
            st.dataframe(
                corr_df.head(10),
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "⬇️ Download feature_correlation.csv",
                dataframe_to_csv_bytes(corr_df),
                file_name="feature_correlation.csv",
                mime="text/csv",
                key="download_feature_correlation"
            )
# ------------------------------------------------------------
# TAB 6 — Dream Team Lab
# ------------------------------------------------------------
with tab_dream:
    st.subheader("🏆 Dream Team Lab")
    if "prediction_log_master_enriched" not in st.session_state:
        st.info(
            "Run Backtesting first."
        )
    else:
        warehouse = (
            st.session_state[
                "prediction_log_master_enriched"
            ]
        )
        st.success(
            f"{len(warehouse)} rows available."
        )
        st.dataframe(
            warehouse.head(50),
            use_container_width=True,
            hide_index=True
        )
        run_options = (
            warehouse["run_id"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        selected_run = st.selectbox(
            "Select Run",
            run_options
        )
        strategy_filter = st.selectbox(
            "Strategy",
            [
                "All Strategies",
                "1. Optimized Team",
                "2. Aggressive Alternative",
                "3. Conservative Alternative"
            ],
            key="dream_strategy_filter"
        )
        run_df = warehouse[
            warehouse["run_id"].astype(str)
            == str(selected_run)
        ].copy()
        if strategy_filter != "All Strategies":
            run_df = run_df[
                run_df["strategy"]
                == strategy_filter
            ].copy()
        if run_df.empty:
            st.warning(
                "No rows available for the selected run and strategy."
            )
            st.stop()
        run_tournament = (
            run_df["tournament"]
            .iloc[0]
        )
        run_year = int(
            pd.to_numeric(
                run_df["year"],
                errors="coerce"
            ).iloc[0]
        )
        budget = float(
            pd.to_numeric(
                run_df["budget"],
                errors="coerce"
            ).iloc[0]
        )
        team_size = int(
            pd.to_numeric(
                run_df["team_size"],
                errors="coerce"
            ).iloc[0]
        )
        st.info(
            f"""
            Tournament = {run_tournament}
            | Year = {run_year}
            | Budget = {budget}
            | Team Size = {team_size}
            """
        )
        st.write("Rows in run:", len(run_df))
        st.write(
            run_df[
                ["player","strategy"]
            ]
            .sort_values(
                ["player","strategy"]
            )       
        )
        run_df["player_norm"] = (
            run_df["player"]
            .apply(normalize_player_name)
            )
        available_players_df = (
            run_df
            .sort_values(
                "expected_points",
                ascending=False
            )
            .drop_duplicates(
                subset=["player_norm"]
            )
        )
        st.write(
            "Players available:",
            len(available_players_df)
        )
        st.dataframe(
            available_players_df[
                [
                    "player",
                    "credits",
                    "actual_points",
                    "strategy"
                ]
            ],
            use_container_width=True
        )
        c1, c2 = st.columns(2)
        with c1:
            st.metric(
                "Budget",
                budget
            )
        with c2:
            st.metric(
                "Team Size",
                team_size
            )
        required_cols = [
            "player",
            "credits",
            "actual_points"
        ]
        missing_cols = [
            c for c in required_cols
            if c not in run_df.columns
        ]
        if missing_cols:
            st.error(
                f"Missing columns: {missing_cols}"
            )
            st.stop()
# ------------------------------------------------------------
# TAB 7 — Ideal Team Backtest
# ------------------------------------------------------------
with tab_ideal:
    st.subheader("🏆 Suggested Team vs True Ideal Backtest")
    st.caption(
        "V17.1 evaluates the team actually stored as 1. Optimized Team in the "
        "Prediction Warehouse. It does not rebuild the suggested team ex post."
    )
    # ----------------------------------------------------
    # Existing Tournament Navigation
    # ----------------------------------------------------
    capture_history_df = load_capture_history()
    if not capture_history_df.empty:
        st.markdown(
            "### Existing Tournament History"
        )
        capture_history_display_df = capture_history_df.copy()
        new_history_columns = [
            "minimum_target_round",
            "deep_run_hits",
            "deep_run_hit_rate_pct",
            "precision_at_k_pct",
            "successful_picks",
            "acceptable_picks",
            "below_expectations_picks",
            "failed_picks",
        ]
        capture_history_display_df["history_schema"] = (
            "V17.1"
            if all(c in capture_history_display_df.columns for c in new_history_columns)
            else "Mixed / legacy rows"
        )
        preferred_history_columns = [
            "run_id", "tournament", "year", "budget", "team_size",
            "suggested_team_actual_points", "expected_team_actual_points",
            "true_ideal_points", "gap_vs_true_ideal", "capture_rate_pct",
            "minimum_target_round", "deep_run_hits",
            "deep_run_hit_rate_pct", "overlap_count", "precision_at_k_pct",
            "successful_picks", "acceptable_picks",
            "below_expectations_picks", "failed_picks", "history_schema",
        ]
        remaining_history_columns = [
            c for c in capture_history_display_df.columns
            if c not in preferred_history_columns
        ]
        capture_history_display_df = capture_history_display_df[
            [c for c in preferred_history_columns if c in capture_history_display_df.columns]
            + remaining_history_columns
        ]
        if "capture_rate_pct" in capture_history_display_df.columns:
            capture_history_display_df["capture_rate_pct"] = pd.to_numeric(
                capture_history_display_df["capture_rate_pct"],
                errors="coerce"
            )
            capture_history_display_df = capture_history_display_df.sort_values(
                "capture_rate_pct",
                ascending=False
            )
        st.dataframe(
            capture_history_display_df,
            use_container_width=True,
            hide_index=True
        )
        st.info(
            "Puoi navigare i tornei già analizzati oppure caricare un ranking_completo.csv per analizzare un nuovo torneo. "
            "Se ricarichi un torneo già esistente, il risultato storico verrà aggiornato."
        )
        history_labels_df = capture_history_df.copy()
        history_labels_df["capture_rate_pct"] = pd.to_numeric(
            history_labels_df["capture_rate_pct"],
            errors="coerce"
        )
        history_labels_df["history_label"] = (
            history_labels_df["tournament"].astype(str)
            + " "
            + history_labels_df["year"].astype(str)
            + " | Capture "
            + history_labels_df["capture_rate_pct"].round(1).astype(str)
            + "%"
            + " | Run "
            + history_labels_df["run_id"].astype(str)
        )
        selected_history_label = st.selectbox(
            "Review existing tournament",
            history_labels_df["history_label"].tolist(),
            key="ideal_history_selector"
        )
        selected_history_row = history_labels_df[
            history_labels_df["history_label"]
            == selected_history_label
        ].iloc[0]
        selected_history_run_id = selected_history_row["run_id"]
        st.markdown(
            "#### Historical Tournament Summary"
        )
        h1, h2, h3, h4 = st.columns(4)
        with h1:
            st.metric(
                "Tournament",
                selected_history_row["tournament"]
            )
        with h2:
            st.metric(
                "Capture Rate",
                f"{selected_history_row['capture_rate_pct']:.1f}%"
            )
        with h3:
            st.metric(
                "Gap",
                selected_history_row["gap_vs_true_ideal"]
            )
        with h4:
            st.metric(
                "Overlap",
                selected_history_row["overlap_count"]
            )
        if "deep_run_hit_rate_pct" in selected_history_row.index:
            h5, h6, h7 = st.columns(3)
            with h5:
                st.metric(
                    "Minimum Target",
                    selected_history_row.get("minimum_target_round", "-")
                )
            with h6:
                st.metric(
                    "Deep-Run Hit Rate",
                    f"{pd.to_numeric(selected_history_row.get('deep_run_hit_rate_pct'), errors='coerce'):.1f}%"
                )
            with h7:
                st.metric(
                    "Precision@K",
                    f"{pd.to_numeric(selected_history_row.get('precision_at_k_pct'), errors='coerce'):.1f}%"
                )
        else:
            st.info(
                "Legacy history row: rerun and save this tournament to populate "
                "the V17.1 ex-post KPIs."
            )
        historical_artifacts = load_ideal_backtest_artifacts(
            selected_history_run_id
        )
        has_any_artifact = any(
            isinstance(df, pd.DataFrame) and not df.empty
            for df in historical_artifacts.values()
        )
        if has_any_artifact:
            st.success(
                "Artifact dettagliati trovati per questo torneo."
            )
            (
                tab_expected_team,
                tab_true_ideal_team,
                tab_actual_pool,
                tab_missed_players,
                tab_selected_not_ideal,
                tab_ideal_pool
            ) = st.tabs(
                [
                    "Actually Suggested Team",
                    "True Ideal Team",
                    "Actual Pool",
                    "Missed Players",
                    "Selected Not Ideal",
                    "Ideal Pool"
                ]
            )
            expected_team_df = historical_artifacts.get(
                "suggested_team",
                pd.DataFrame()
            )
            if expected_team_df.empty:
                expected_team_df = historical_artifacts.get(
                    "expected_team",
                    pd.DataFrame()
                )
            true_ideal_team_df = historical_artifacts.get(
                "true_ideal_team",
                pd.DataFrame()
            )
            actual_pool_df = historical_artifacts.get(
                "actual_pool",
                pd.DataFrame()
            )
            missed_df_hist = historical_artifacts.get(
                "missed_true_ideal_players",
                pd.DataFrame()
            )
            selected_not_ideal_df_hist = historical_artifacts.get(
                "selected_not_ideal_players",
                pd.DataFrame()
            )
            ideal_pool_df_hist = historical_artifacts.get(
                "ideal_pool",
                pd.DataFrame()
            )
            with tab_expected_team:
                st.markdown("#### Actually Suggested Team")
                if not expected_team_df.empty:
                    st.dataframe(
                        expected_team_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "Suggested Team non salvato per questo torneo."
                    )
            with tab_true_ideal_team:
                st.markdown("#### True Ideal Team")
                if not true_ideal_team_df.empty:
                    st.dataframe(
                        true_ideal_team_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "True Ideal Team non salvato per questo torneo."
                    )
            with tab_actual_pool:
                st.markdown("#### Actual Pool")
                if not actual_pool_df.empty:
                    st.dataframe(
                        actual_pool_df,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "Actual Pool non salvato per questo torneo."
                    )
            with tab_missed_players:
                st.markdown("#### Missed Players")
                if not missed_df_hist.empty:
                    st.dataframe(
                        missed_df_hist,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "Missed Players non salvati per questo torneo."
                    )
            with tab_selected_not_ideal:
                st.markdown("#### Selected Not Ideal")
                if not selected_not_ideal_df_hist.empty:
                    st.dataframe(
                        selected_not_ideal_df_hist,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "Selected Not Ideal non salvato per questo torneo."
                    )
            with tab_ideal_pool:
                st.markdown("#### Ideal Pool")
                if not ideal_pool_df_hist.empty:
                    st.dataframe(
                        ideal_pool_df_hist,
                        use_container_width=True,
                        hide_index=True
                    )
                else:
                    st.info(
                        "Ideal Pool non salvato per questo torneo."
                    )
        else:
            st.info(
                "Questo torneo è stato analizzato prima "
                "dell'introduzione del salvataggio degli artifact dettagliati."
            )
            st.write(
                "Run ID:",
                selected_history_run_id
            )
    # ----------------------------------------------------
    # Analyze New Tournament
    # ----------------------------------------------------
    st.markdown(
        "### Analyze New Tournament"
    )
    ranking_file = st.file_uploader(
        "Carica ranking_completo.csv",
        type=["csv"],
        key="ideal_ranking"
    )
    if ranking_file:
        ranking_df = pd.read_csv(
            ranking_file,
            sep=";",
            decimal=",",
            encoding="utf-8-sig"
        )
        st.session_state["ranking_df"] = ranking_df
        st.success(
            f"{len(ranking_df)} players loaded"
        )
        with st.expander("DEBUG Columns"):
            st.write(
                ranking_df.columns.tolist()
            )
        st.dataframe(
            ranking_df.head(20)
        )
        required_cols = [
            "Player",
            "Smash IT Credits CW N",
            "expected_points_v13",
            "rank_v13"
        ]
        missing = [
            c for c in required_cols
            if c not in ranking_df.columns
        ]
        if missing:
            st.error(
                f"Missing columns: {missing}"
            )
            st.stop()
        # ----------------------------------------------------
        # Build ideal pool from ranking_completo.csv
        # ----------------------------------------------------
        base_cols = [
            "Player",
            "Smash IT Credits CW N",
            "expected_points_v13",
            "rank_v13"
        ]
        feature_cols = [
            "seed",
            "entry",
            "ioc",
            "real_draw_size",
            "draw_size",
            "bracket_size",
            "r1_match",
            "overall_elo",
            "selected_surface_elo",
            "peak_elo",
            "recent_form",
            "surface_form_60d",
            "same_surface_ratio_60d",
            "fatigue_load",
            "minutes_30d",
            "service_dominance",
            "return_dominance",
            "qualifier_momentum_raw",
            "local_home_raw",
            "value_index",
            "matches_in_db"
        ]
        available_cols = [
            c for c in base_cols + feature_cols
            if c in ranking_df.columns
        ]
        ideal_pool = ranking_df[
            available_cols
        ].copy()
        ideal_pool = ideal_pool.rename(
            columns={
                "Player": "player",
                "Smash IT Credits CW N": "credits",
                "expected_points_v13": "expected_points"
            }
        )
        ideal_pool["credits"] = pd.to_numeric(
            ideal_pool["credits"],
            errors="coerce"
        )
        ideal_pool["expected_points"] = pd.to_numeric(
            ideal_pool["expected_points"],
            errors="coerce"
        )
        ideal_pool = ideal_pool.dropna(
            subset=[
                "credits",
                "expected_points"
            ]
        ).copy()
        ideal_pool["credits"] = ideal_pool["credits"].astype(float)
        ideal_pool["expected_points"] = ideal_pool["expected_points"].astype(float)
        # ----------------------------------------------------
        # Select prediction run and recover real tournament params
        # ----------------------------------------------------
        if "prediction_log_master" not in st.session_state:
            st.warning(
                "Prediction Warehouse not loaded."
            )
            st.stop()
        warehouse = st.session_state[
            "prediction_log_master"
        ]
        available_runs = sorted(
            warehouse["run_id"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )
        selected_run = st.selectbox(
            "Select Prediction Run",
            available_runs,
            key="ideal_run_selector"
        )
        run_df = warehouse[
            warehouse["run_id"].astype(str)
            == str(selected_run)
        ].copy()
        if run_df.empty:
            st.warning(
                "Selected run not found in Prediction Warehouse."
            )
            st.stop()
        run_tournament = (
            run_df["tournament"]
            .iloc[0]
        )
        run_year = int(
            pd.to_numeric(
                run_df["year"],
                errors="coerce"
            ).iloc[0]
        )
        budget = float(
            pd.to_numeric(
                run_df["budget"],
                errors="coerce"
            ).iloc[0]
        )
        team_size = int(
            pd.to_numeric(
                run_df["team_size"],
                errors="coerce"
            ).iloc[0]
        )
        st.success(
            f"Run loaded | Tournament={run_tournament} | Year={run_year} | Budget={budget} | Team Size={team_size}"
        )
        if len(ideal_pool) < team_size:
            st.error(
                f"Only {len(ideal_pool)} players available."
            )
            st.stop()
        ranking_df = ranking_df.sort_values(
            "rank_v13"
        )
        ideal_pool = ideal_pool.sort_values(
            "rank_v13"
        ).reset_index(drop=True)
        # ----------------------------------------------------
        # Input diagnostics
        # ----------------------------------------------------
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric(
                "Players",
                len(ranking_df)
            )
        with c2:
            st.metric(
                "Best Expected Points",
                round(
                    ranking_df["expected_points_v13"].max(),
                    1
                )
            )
        with c3:
            st.metric(
                "Avg Credits",
                round(
                    ideal_pool["credits"].mean(),
                    1
                )
            )
        st.markdown(
            "### Top Predicted Players"
        )
        st.dataframe(
            ranking_df[
                [
                    "Player",
                    "Smash IT Credits CW N",
                    "expected_points_v13",
                    "rank_v13"
                ]
            ].head(20),
            use_container_width=True,
            hide_index=True
        )
        st.markdown(
            "### Ideal Pool"
        )
        st.dataframe(
            ideal_pool.head(20),
            use_container_width=True,
            hide_index=True
        )
        st.markdown(
            "### Optimization Parameters"
        )
        p1, p2 = st.columns(2)
        with p1:
            st.metric(
                "Budget",
                budget
            )
        with p2:
            st.metric(
                "Team Size",
                team_size
            )
        st.write(
            "Total pool expected points:",
            round(
                ideal_pool["expected_points"].sum(),
                2
            )
        )
        st.write(
            "Total pool credits:",
            round(
                ideal_pool["credits"].sum(),
                2
            )
        )
        # ----------------------------------------------------
        # Expected Team Optimizer Check
        # ----------------------------------------------------
        # Valuta la squadra realmente suggerita nel run, non una ricostruzione ex post.
        optimized_run_df = run_df[run_df["strategy"].astype(str) == "1. Optimized Team"].copy()
        optimized_run_df["player_norm_join"] = optimized_run_df["player"].apply(normalize_player_name)
        pool_for_join = ideal_pool.copy()
        pool_for_join["player_norm_join"] = pool_for_join["player"].apply(normalize_player_name)
        ideal_team_df = pool_for_join[pool_for_join["player_norm_join"].isin(optimized_run_df["player_norm_join"])].copy()
        run_values = optimized_run_df[["player_norm_join", "expected_points", "credits"]].rename(columns={"expected_points":"run_expected_points", "credits":"run_credits"})
        ideal_team_df = ideal_team_df.merge(run_values, on="player_norm_join", how="left")
        ideal_team_df["expected_points"] = pd.to_numeric(ideal_team_df["run_expected_points"], errors="coerce").fillna(ideal_team_df["expected_points"])
        ideal_team_df["credits"] = pd.to_numeric(ideal_team_df["run_credits"], errors="coerce").fillna(ideal_team_df["credits"])
        ideal_team_df = ideal_team_df.drop(columns=["run_expected_points", "run_credits"], errors="ignore")
        ideal_points = float(ideal_team_df["expected_points"].sum())
        if optimized_run_df.empty:
            st.error(
                "The selected run does not contain strategy: 1. Optimized Team."
            )
            st.stop()
        if len(ideal_team_df) != team_size:
            missing_suggested_players = sorted(
                set(optimized_run_df["player_norm_join"])
                - set(ideal_team_df["player_norm_join"])
            )
            st.error(
                f"Actually Suggested Team incomplete: found {len(ideal_team_df)} "
                f"players, expected {team_size}."
            )
            st.write("Unmatched normalized players:", missing_suggested_players)
            st.stop()
        if float(ideal_team_df["credits"].sum()) > float(budget) + 1e-9:
            st.error("Actually Suggested Team exceeds the run budget.")
            st.stop()
        with st.expander("DEBUG Suggested Team Recovery"):
            if not ideal_team_df.empty:
                st.write(
                    ideal_team_df[
                        [
                            "player",
                            "credits",
                            "expected_points"
                        ]
                    ]
                )
                st.write(
                    "Credits:",
                    ideal_team_df["credits"].sum()
                )
                st.write(
                    "Expected:",
                    ideal_team_df["expected_points"].sum()
                )
            st.write(
                "Top 20 expected points pool"
            )
            st.write(
                ideal_pool.sort_values(
                    "expected_points",
                    ascending=False
                )[
                    [
                        "player",
                        "credits",
                        "expected_points",
                        "rank_v13"
                    ]
                ].head(20)
            )
        if ideal_team_df.empty:
            st.error(
                "Unable to generate ideal team."
            )
            st.stop()
        st.success(
            f"Actually suggested team recovered ({len(ideal_team_df)} players)"
        )
        total_credits = (
            ideal_team_df["credits"]
            .sum()
        )
        k1, k2, k3 = st.columns(3)
        with k1:
            st.metric(
                "Players",
                len(ideal_team_df)
            )
        with k2:
            st.metric(
                "Credits Used",
                round(
                    total_credits,
                    1
                )
            )
        with k3:
            st.metric(
                "Suggested Team Forecast",
                round(
                    ideal_points,
                    1
                )
            )
        st.markdown(
            "### Actually Suggested Team"
        )
        st.dataframe(
            ideal_team_df[
                [
                    "player",
                    "credits",
                    "expected_points",
                    "rank_v13"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )
        # ----------------------------------------------------
        # TRUE IDEAL TEAM BACKTEST - using actual_points
        # ----------------------------------------------------
        st.markdown(
            "### True Ideal Team Backtest"
        )
        if "actual_results" not in st.session_state:
            st.info(
                "Load Actual Results first to calculate the true ideal team."
            )
            st.stop()
        actual_df = st.session_state[
            "actual_results"
        ]
        if "tourney_name" not in actual_df.columns:
            st.warning(
                "Actual results do not contain tourney_name."
            )
            st.stop()
        st.info(
            f"Actual results are filtered automatically using selected run: {run_tournament} {run_year}"
        )
        actual_pool = build_actual_points_for_pool(
            pool_df=ideal_pool,
            actual_df=actual_df,
            actual_tournament=run_tournament,
            actual_year=run_year,
            points_per_win=POINTS_PER_WIN
        )
        st.write(
            "Players with actual points > 0:",
            len(
                actual_pool[
                    actual_pool["actual_points"] > 0
                ]
            )
        )
        st.write(
                actual_pool[
                    actual_pool["actual_points"] > 0
            ]
            .sort_values(
                "actual_points",
                ascending=False
            )        
        )
        st.markdown(
            "#### Actual Pool"
        )
        st.dataframe(
            actual_pool[
                [
                    "player",
                    "credits",
                    "expected_points",
                    "actual_wins",
                    "actual_points",
                    "rank_v13"
                ]
            ].sort_values(
                "actual_points",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )
        with st.expander("DEBUG Actual Pool"):
            st.write(
                "Players with actual points > 0"
            )
            st.dataframe(
                actual_pool[
                    actual_pool["actual_points"] > 0
                ].sort_values(
                    "actual_points",
                    ascending=False
                ),
                use_container_width=True,
                hide_index=True
            )
        if actual_pool["actual_points"].sum() <= 0:
            available_actual_tournaments = sorted(
                actual_df["tourney_name"].dropna().astype(str).unique().tolist()
            )
            st.error(
                "Nessun risultato reale abbinato al torneo selezionato. "
                "Il True Ideal Team non può essere calcolato con tutti i punti a zero."
            )
            with st.expander("Diagnostica abbinamento torneo"):
                st.write("Torneo/run richiesto:", run_tournament, run_year)
                st.write("Chiave normalizzata:", normalize_tournament_name(run_tournament))
                st.write("Tornei presenti negli Actual Results:", available_actual_tournaments)
            st.stop()
        actual_ideal_team_df, actual_ideal_points, actual_ideal_credits = optimize_team_by_score(
            pool_df=actual_pool,
            score_col="actual_points",
            budget=budget,
            team_size=team_size
        )
        if actual_ideal_team_df.empty:
            st.warning(
                "Unable to generate true ideal team from actual results."
            )
            st.stop()
        st.success(
            f"True ideal team generated ({len(actual_ideal_team_df)} players)"
        )
        a1, a2, a3 = st.columns(3)
        with a1:
            st.metric(
                "Actual Ideal Players",
                len(actual_ideal_team_df)
            )
        with a2:
            st.metric(
                "Actual Ideal Credits",
                round(
                    actual_ideal_credits,
                    1
                )
            )
        with a3:
            st.metric(
                "Actual Ideal Points",
                round(
                    actual_ideal_points,
                    1
                )
            )
        st.markdown(
            "#### True Ideal Team"
        )
        st.dataframe(
            actual_ideal_team_df[
                [
                    "player",
                    "credits",
                    "expected_points",
                    "actual_wins",
                    "actual_points",
                    "rank_v13"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )
        # ----------------------------------------------------
        # Gap Analysis
        # ----------------------------------------------------
        actual_pool["player_norm_eval"] = actual_pool["player"].apply(normalize_player_name)
        expected_norms = set(ideal_team_df["player"].apply(normalize_player_name))
        expected_team_with_actuals = actual_pool[actual_pool["player_norm_eval"].isin(expected_norms)].copy()
        expected_team_actual_points = (
            expected_team_with_actuals["actual_points"]
            .sum()
        )
        gap_points = (
            actual_ideal_points
            - expected_team_actual_points
        )
        capture_rate = (
            expected_team_actual_points
            / actual_ideal_points
            * 100
            if actual_ideal_points > 0
            else 0
        )
        st.markdown(
            "#### Gap Analysis"
        )
        g1, g2, g3 = st.columns(3)
        with g1:
            st.metric(
                "Suggested Team Actual Points",
                round(
                    expected_team_actual_points,
                    1
                )
            )
        with g2:
            st.metric(
                "Gap vs True Ideal",
                round(
                    gap_points,
                    1
                )
            )
        with g3:
            st.metric(
                "Capture Rate",
                f"{capture_rate:.1f}%"
            )
        suggested_name_map = dict(
            zip(
                ideal_team_df["player"].apply(normalize_player_name),
                ideal_team_df["player"].astype(str),
            )
        )
        true_ideal_name_map = dict(
            zip(
                actual_ideal_team_df["player"].apply(normalize_player_name),
                actual_ideal_team_df["player"].astype(str),
            )
        )
        overlap_norms = set(suggested_name_map) & set(true_ideal_name_map)
        overlap_players = sorted(
            suggested_name_map[norm] for norm in overlap_norms
        )
        st.write(
            "Overlapping players:",
            overlap_players
        )
        expected_players = set(suggested_name_map)
        true_ideal_players = set(true_ideal_name_map)
        missed_player_norms = true_ideal_players - expected_players
        selected_not_ideal_norms = expected_players - true_ideal_players
        missed_players = sorted(
            true_ideal_name_map[norm] for norm in missed_player_norms
        )
        selected_but_not_ideal = sorted(
            suggested_name_map[norm] for norm in selected_not_ideal_norms
        )
        missed_df = actual_pool[
            actual_pool["player"].astype(str).isin(missed_players)
        ].copy()
        selected_not_ideal_df = actual_pool[
            actual_pool["player"].astype(str).isin(selected_but_not_ideal)
        ].copy()
        # ----------------------------------------------------
        # V17.1 ex-post KPIs for the actually suggested team
        # ----------------------------------------------------
        suggested_team_evaluation_df = expected_team_with_actuals.copy()
        target_round = (
            suggested_team_evaluation_df["minimum_target_round"].dropna().iloc[0]
            if "minimum_target_round" in suggested_team_evaluation_df.columns
            and not suggested_team_evaluation_df["minimum_target_round"].dropna().empty
            else minimum_target_round(infer_tournament_category(run_tournament))
        )
        deep_run_hits = int(
            suggested_team_evaluation_df.get(
                "minimum_target_reached",
                pd.Series(False, index=suggested_team_evaluation_df.index),
            ).fillna(False).astype(bool).sum()
        )
        deep_run_hit_rate_pct = (
            deep_run_hits / team_size * 100 if team_size > 0 else 0.0
        )
        precision_at_k_pct = (
            len(overlap_norms) / team_size * 100 if team_size > 0 else 0.0
        )
        performance_counts = (
            suggested_team_evaluation_df.get(
                "performance_class",
                pd.Series(dtype="object"),
            ).value_counts()
        )
        successful_picks = int(performance_counts.get("Full success", 0))
        acceptable_picks = int(performance_counts.get("Acceptable", 0))
        below_expectations_picks = int(
            performance_counts.get("Below expectations", 0)
        )
        failed_picks = int(performance_counts.get("Failure", 0))

        st.markdown("#### V17.1 Ex-post Evaluation")
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            st.metric("Minimum Target", target_round)
        with e2:
            st.metric("Deep-Run Hits", f"{deep_run_hits}/{team_size}")
        with e3:
            st.metric("Deep-Run Hit Rate", f"{deep_run_hit_rate_pct:.1f}%")
        with e4:
            st.metric("Precision@K", f"{precision_at_k_pct:.1f}%")

        suggested_detail_columns = [
            "player", "credits", "expected_points", "actual_wins",
            "actual_points", "prediction_error", "efficiency_ratio",
            "actual_best_round", "minimum_target_round",
            "minimum_target_reached", "performance_class",
        ]
        st.markdown("##### Actually Suggested Team Player Evaluation")
        st.dataframe(
            suggested_team_evaluation_df[
                [c for c in suggested_detail_columns
                 if c in suggested_team_evaluation_df.columns]
            ].sort_values("actual_points", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        # ----------------------------------------------------
        # Capture Rate History
        # ----------------------------------------------------
        history_row = {
            "run_id": selected_run,
            "tournament": run_tournament,
            "year": run_year,
            "budget": budget,
            "team_size": team_size,
            "history_schema_version": MODEL_LAB_VERSION,
            "suggested_team_actual_points": round(
                expected_team_actual_points,
                1
            ),
            # Legacy-compatible alias retained for existing reports.
            "expected_team_actual_points": round(
                expected_team_actual_points,
                1
            ),
            "true_ideal_points": round(
                actual_ideal_points,
                1
            ),
            "gap_vs_true_ideal": round(
                gap_points,
                1
            ),
            "capture_rate_pct": round(
                capture_rate,
                1
            ),
            "expected_team_credits": round(
                ideal_team_df["credits"].sum(),
                1
            ),
            "true_ideal_credits": round(
                actual_ideal_credits,
                1
            ),
            "overlap_players": ", ".join(
                overlap_players
            ),
            "overlap_count": len(
                overlap_players
            ),
            "minimum_target_round": target_round,
            "deep_run_hits": deep_run_hits,
            "deep_run_hit_rate_pct": round(deep_run_hit_rate_pct, 1),
            "precision_at_k_pct": round(precision_at_k_pct, 1),
            "successful_picks": successful_picks,
            "acceptable_picks": acceptable_picks,
            "below_expectations_picks": below_expectations_picks,
            "failed_picks": failed_picks,
        }
        capture_history_df = load_capture_history()
        capture_history_df = pd.concat(
            [
                capture_history_df,
                pd.DataFrame(
                    [
                        history_row
                    ]
                )
            ],
            ignore_index=True
        )
        capture_history_df = capture_history_df.drop_duplicates(
            subset=[
                "tournament",
                "year"
            ],
            keep="last"
        )
        if st.button(
            "💾 Save Ideal Backtest History and Artifacts to GitHub",
            key=f"save_full_ideal_backtest_{selected_run}"
        ):
            capture_saved = save_capture_history(
                capture_history_df
            )
            save_ideal_backtest_artifacts(
                run_id=selected_run,
                ideal_pool=ideal_pool,
                ideal_team_df=ideal_team_df,
                actual_pool=actual_pool,
                actual_ideal_team_df=actual_ideal_team_df,
                missed_df=missed_df,
                selected_not_ideal_df=selected_not_ideal_df
            )
            if "prediction_log_master_enriched" in st.session_state:
                del st.session_state[
                    "prediction_log_master_enriched"
                ]
            st.success(
                "Ideal Backtest History and detailed artifacts saved to GitHub."
            )
        else:
            st.info(
                "Ideal Backtest calcolato. Premi il pulsante per salvare storico e artifact dettagliati su GitHub."
            )
        st.markdown(
            "#### Capture Rate History"
        )
        compact_history_columns = [
            "tournament", "year", "capture_rate_pct",
            "gap_vs_true_ideal", "suggested_team_actual_points",
            "expected_team_actual_points", "true_ideal_points",
            "minimum_target_round", "deep_run_hits",
            "deep_run_hit_rate_pct", "precision_at_k_pct",
            "successful_picks", "acceptable_picks",
            "below_expectations_picks", "failed_picks",
        ]
        st.dataframe(
            capture_history_df[
                [c for c in compact_history_columns
                 if c in capture_history_df.columns]
            ]
            .sort_values(
                "capture_rate_pct"
            ),
            use_container_width=True,
            hide_index=True
        )
        capture_history_df = load_capture_history()
        if (
            not capture_history_df.empty
            and "capture_rate_pct" in capture_history_df.columns
        ):
            capture_history_df = capture_history_df.sort_values(
                "capture_rate_pct"
            )
        capture_history_df = capture_history_df.sort_values(
            [
                "year",
                "tournament"
            ],
            ascending=[
                False,
                True
            ]
        )
        st.dataframe(
            capture_history_df,
            use_container_width=True,
            hide_index=True
        )
        st.download_button(
            "⬇️ Download capture_rate_history.csv",
            dataframe_to_csv_bytes(
                capture_history_df
            ),
            file_name="capture_rate_history.csv",
            mime="text/csv",
            key="download_capture_rate_history"
        )
        if not capture_history_df.empty:
            st.markdown(
                "#### Capture Rate Summary"
            )
            avg_capture_rate = (
                capture_history_df[
                    "capture_rate_pct"
                ].mean()
            )
            total_expected_actual = (
                capture_history_df[
                    "expected_team_actual_points"
                ].sum()
            )
            total_true_ideal = (
                capture_history_df[
                    "true_ideal_points"
                ].sum()
            )
            total_gap = (
                capture_history_df[
                    "gap_vs_true_ideal"
                ].sum()
            )
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.metric(
                    "Tournaments Reviewed",
                    len(
                        capture_history_df
                    )
                )
            with s2:
                st.metric(
                    "Average Capture Rate",
                    f"{avg_capture_rate:.1f}%"
                )
            with s3:
                st.metric(
                    "Total Gap",
                    round(
                        total_gap,
                        1
                    )
                )
            with s4:
                portfolio_capture_rate = (
                    total_expected_actual
                    / total_true_ideal
                    * 100
                    if total_true_ideal > 0
                    else 0
                )
                st.metric(
                    "Portfolio Capture Rate",
                    f"{portfolio_capture_rate:.1f}%"
                )
        # ------------------------------------------------
        # Missed Value Feature Analysis
        # ------------------------------------------------
        st.markdown(
            "#### Missed Value Feature Analysis"
        )
        expected_players = set(
            ideal_team_df["player"]
            .astype(str)
            .tolist()
        )
        true_ideal_players = set(
            actual_ideal_team_df["player"]
            .astype(str)
            .tolist()
        )
        missed_players = sorted(
            true_ideal_players
            -
            expected_players
        )
        selected_but_not_ideal = sorted(
            expected_players
            -
            true_ideal_players
        )
        st.write(
            "Missed true ideal players:",
             missed_players
        )
        st.write(
            "Selected but not in true ideal:",
            selected_but_not_ideal
        )
        missed_df = actual_pool[
            actual_pool["player"]
            .astype(str)
            .isin(missed_players)
        ].copy()
        selected_not_ideal_df = actual_pool[
            actual_pool["player"]
            .astype(str)
            .isin(selected_but_not_ideal)
        ].copy()
        comparison_cols = [
            "player",
            "credits",
            "expected_points",
            "actual_wins",
            "actual_points",
            "rank_v13"
        ]
        optional_feature_cols = [
            "seed",
            "overall_elo",
            "selected_surface_elo",
            "peak_elo",
            "recent_form",
            "surface_form_60d",
            "same_surface_ratio_60d",
            "fatigue_load",
            "minutes_30d",
            "service_dominance",
            "return_dominance",
            "qualifier_momentum_raw",
            "local_home_raw",
            "value_index",
            "matches_in_db"
        ]
        available_feature_cols = [
            c for c in optional_feature_cols
            if c in actual_pool.columns
        ]
        display_cols = (
            comparison_cols
            + available_feature_cols
        )
        display_cols = [
            c for c in display_cols
            if c in actual_pool.columns
        ]
        st.markdown(
            "##### Missed True Ideal Players"
        )
        st.dataframe(
            missed_df[
                display_cols
            ].sort_values(
                "actual_points",
                ascending=False
            ),
            use_container_width=True,
            hide_index=True
        )
        st.markdown(
            "##### Selected Players Not In True Ideal"
        )
        st.dataframe(
            selected_not_ideal_df[
                display_cols
            ].sort_values(
                "expected_points",
                ascending=False
             ),
             use_container_width=True,
            hide_index=True
        )
        # ------------------------------------------------
        # Underestimation metrics
        # ------------------------------------------------
        missed_df["actual_minus_expected"] = (
            missed_df["actual_points"]
            -
            missed_df["expected_points"]
        )
        missed_df["actual_to_expected_ratio"] = (
             missed_df["actual_points"]
            /
            missed_df["expected_points"]
        ).replace(
            [float("inf")],
            0
        ).fillna(0)
        missed_df["actual_points_per_credit"] = (
            missed_df["actual_points"]
            /
            missed_df["credits"]
        ).replace(
            [float("inf")],
            0
        ).fillna(0)
        st.markdown(
            "##### Biggest Underestimated Players"
        )
        st.dataframe(
            missed_df[
                [
                    "player",
                    "credits",
                    "expected_points",
                    "actual_points",
                    "actual_minus_expected",
                    "actual_to_expected_ratio",
                    "actual_points_per_credit",
                    "rank_v13"
                ]
            ].sort_values(
                "actual_minus_expected",
                ascending=False
            ),
            use_container_width=True,
             hide_index=True
        )
