# Stan Zakontraktowania KSE (SZk)

Prognoza stanu zakontraktowania KSE (raport SK publikowany przez PSE) w rozdzielczości
15 minut — 96 interwałów na dobę. Projekt liczy dwie prognozy:

| warstwa | co robi | kiedy | model |
|---|---|---|---|
| **Forecast D-1** | prognoza całej jutrzejszej doby | zamrażana o **20:00 dnia poprzedniego** (cutoff) | HistGradientBoostingRegressor |
| **Nowcast (D)** | śróddzienna korekta prognozy D-1 | co 15 minut w trakcie doby dostawy | regresja liniowa (Ridge) |

Punkt odniesienia: oficjalna prognoza PSE z doby D-1.

## Jak działa forecast (D-1)

1. O 20:00 w dobie D-1 składana jest tabela **point-in-time**: wchodzą wyłącznie dane,
   które o tej godzinie były już opublikowane (z każdego źródła bierzemy ostatnią
   wartość znaną przed cutoffem).
2. Cechy: raport SK (prognoza PSE D-1), plany BPKD/PKD/PK5 (zapotrzebowanie, rezerwy,
   generacja PV/wiatr), ceny mocy bilansujących (CMB), ceny RDN (day-ahead ENTSO-E [EUR]
   oraz fixing TGE [PLN + wolumen]) i kalendarz.
3. Model: **HistGradientBoostingRegressor** — osobny na każdy typ dnia:

| typ dnia | okno treningu (`n_history`) | parametry |
|---|---|---|
| dzień roboczy | 90 ostatnich dni roboczych | regularyzowane (`WORKDAY_REGULARIZED_PARAMS`) |
| sobota | 15 ostatnich sobót | domyślne |
| niedziela/święto | 15 ostatnich niedziel | domyślne |

**Dlaczego HGBR:** łapie nieliniowości i interakcje między źródłami, toleruje
braki w dziurawych źródłach, nie wymaga skalowania cech i dobrze radzi sobie na
oknach 15–90 dni. Model przewiduje pełną wartość SZk (nie odchyłkę) — takie podejście
wygrywało w uczciwym backteście z przewidywaniem odchyłek we wszystkich typach dni.

**Walidacja:** walk-forward na uczciwych foldach (etykiety as-of) — każda doba prognozowana
modelem trenowanym wyłącznie na wcześniejszych dobach; MAE vs prognoza PSE, raportowane
per bucket leadu przez `python main.py nowcast-backtest <start> <end>`.

## Jak działa nowcast (D)

W trakcie doby dostawy PSE publikuje `prognoza_d` kwadrans po kwadransie (~30 min po końcu
interwału). Nowcast uruchamia się co 15 minut (96 uruchomień na dobę) i dla każdego
przyszłego interwału koryguje zamrożoną prognozę D-1:

```
nowcast = prognoza_D-1 + korekta(sygnały śróddzienne)
```

Korektę liczy prosta regresja liniowa (Ridge), osobno dla typu dnia i przedziału
horyzontu — na małej próbie (15–30 dób) prostszy model jest stabilniejszy od drzew,
a gdy sygnałów brak, korekta wynosi 0 i nowcast po prostu równa się prognozie D-1.

Cechy:
- `gap_own` — odchyłka opublikowanej `prognoza_d` od naszej D-1,
- delty BPKD/PK5 względem migawki z cutoffu D-1,
- redispatch OZE (redoze) i spread cen IDA2 − RDN.

`lead` = ile minut przed interwałem policzono korektę; im dalej do interwału, tym
mniej wiadomo i tym słabsza korekta.


## Struktura projektu

Katalog główny:

| plik | zawartość |
|---|---|
| `config.py` | same stałe: strefa czasowa, katalog i pliki cache, warianty publikacji, opis źródeł Mongo (`MONGO_SOURCES`: baza + kolekcja albo plik) i konfiguracja zapisu PyXoog (`mongo_update_config`) |
| `ml_config.py` | pokrętła modelowe: okna `n_history`, regularyzacja workday, cechy i parametry korekty Ridge |
| `main.py` | CLI `nowcast-backtest` / `publish` + zapis ramki do Mongo; cała logika siedzi w `utils/` |
| `config_models.py` | typowane obiekty: enumy nazw kolumn SK, mapy nazw BPKD/PK5/redoze, cykl życia danych (ostateczna wartość SK ~D+4, lag publikacji `prognoza_d` ~30 min), `NowcastInputs` (zestaw źródeł śróddziennych) |

Pakiet `utils/`:

| plik | zawartość |
|---|---|
| `download_data.py` | pobieranie źródeł z MongoDB (PyXoog): SK, BPKD, PKD, PK5, CMB, RDN (ENTSO-E), fixing TGE, IDA, redoze. Opis źródła leży w `MONGO_SOURCES`, `read_config` zamienia go na konfigurację PyXoog. Każda ramka wychodzi stąd z `datetime_timezone` w strefie (konwersja raz, PyXoog `convert_datetime_timezone_datatype`), dalsze moduły już nie konwertują. Pliki GridFS (BPKD, PK5, ENTSO-E) schodzą miesiąc po miesiącu i każdy miesiąc jest od razu redukowany (tylko potrzebne kolumny; z ~600 migawek scrapera na dobę zostają te, które zmieniły wartość — odpowiedź „ostatnia publikacja przed chwilą T" jest identyczna), inaczej surowe BPKD za 200 dni to 11,5 mln wierszy i 8,6 GB RAM. Retry na wyścig uploadu GridFS (plik bieżącej doby bywa w trakcie zapisu) |
| `data_processing.py` | budowa tabeli cech: filtr „co było wiadome o 20:00", obsługa zmiany czasu, łączenie źródeł, cechy kalendarzowe, etykiety liczone na moment decyzji, wybór zestawu cech (`feature_columns`) |
| `model.py` | `make_model` (HGBR D-1, stały seed); nazwy cech pamięta sam sklearn (`feature_names_in_`); modele trenują się w pamięci przy każdym `publish`, nic nie jest zapisywane na dysk |
| `backtesting.py` | walk-forward D-1 na etykietach as-of (`walk_forward_backtest`), budowa wierszy treningowych, `build_honest_fold_records` (zwalidowana konfiguracja per typ dnia — wsad treningowy nowcastu) |
| `inference.py` | produkcyjne D-1: `train_models` (model per typ dnia, okno `n_history` ostatnich dni tego typu), `forecast_day` (96 kwadransów z metadanymi decyzji) |
| `nowcast.py` | tabele as-of BPKD/PK5 (jeden budowniczy, klucz 15-minutowy albo godzinowy), tabela nowcastu (interwał × uruchomienie), korekta Ridge per bucket leadu, walk-forward korekty (każdy fold niesie też nieskorygowane `y_pred_d1`, więc baseline nie wymaga osobnego przebiegu), `nowcast_live` (jeden dzień, także nierozliczony — „dzisiaj") i `nowcast_board` (redukcja do 1 wiersza na interwał) |
| `features.py` | store'y per doba w `data_cache/` (tabela PIT, as-of BPKD/PK5, `prognoza_d`, IDA, redoze): `refresh_stores` pobiera i przelicza wyłącznie doby brakujące albo młodsze niż `STORE_REFRESH_DAYS` (SK rozlicza się ~4 dni po dostawie), starsze są ostateczne i czytane z dysku; jedno pobranie zasila wszystkie store'y. `build_pit_table_cached` i `build_nowcast_inputs` tylko czytają. Okno historii dobierane z typu dnia |
| `analysis.py` | przebieg badawczy: `run_nowcast_backtest` + raport MAE per lead (nowcast vs nasza D-1 vs PSE) i istotność dzień-do-dnia |
| `production.py` | przebiegi produkcyjne: `nowcast_for_date` (live D-1 + korekta jednego dnia) i `build_publish_frame` (4 warianty D-1, korekta osobno per wariant, forward-only) |
| `post_process.py` | kształtowanie ramki do bazy: 1 wiersz na interwał, kolumny `forecast_d1_<n>`/`nowcast_<n>`, kolumny wymagane przez PyXoog i Power BI, dtypy |



Podgląd live: **`SZk.ipynb`** — ustaw `SELECTED_DAY = "today"` (albo konkretną datę),
dostajesz tabelę 96 interwałów (nasza D-1, nasz nowcast, korekta, lead) i wykres plotly na
tle prognoz PSE i wartości rzeczywistej. Okno pobierania danych dobiera się automatycznie
z typu dnia (dzień roboczy ≈ 200 dni wstecz, weekend ≈ 225 — bo okna liczone są w dniach
*danego typu*). 

Publikacja: `python main.py publish today` — gęsta ramka (1 wiersz na interwał, 4 warianty D-1 + nowcast per wariant) leci do GridFS `xoog_operator`, pliki miesięczne. Interwały, które się zaczęły, zostają zamrożone (forward-only); `--dry-run` zapisuje ramkę do `data_cache/` bez zapisu do Mongo. Dataflow Power BI — w przygotowaniu.

`data_cache/` na runnerze przeżywa między uruchomieniami (`GIT_CLEAN_FLAGS` w `.gitlab-ci.yml`), więc pierwszy przebieg buduje store'y za ~200 dni (kilka minut), każdy kolejny dociąga tylko ostatnie `STORE_REFRESH_DAYS` dób. `--force-refresh-caches` przelicza całe okno od zera.