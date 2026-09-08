# Stan Zakontraktowania KSE (SZk)

Prognoza stanu zakontraktowania KSE (raport SK publikowany przez PSE) w rozdzielczości
15 minut — 96 interwałów na dobę. Projekt liczy dwie prognozy:

| warstwa | co robi | kiedy | model |
|---|---|---|---|
| **Forecast D-1** | prognoza całej jutrzejszej doby | zamrażana o **20:00 dnia poprzedniego** (cutoff) | HistGradientBoostingRegressor |
| **Nowcast (D)** | śróddzienna korekta prognozy D-1 | co 15 minut w trakcie doby dostawy | regresja liniowa (Ridge) |

Punkty odniesienia: oficjalna prognoza PSE z doby D-1 oraz klimatologia — średnia z
ostatnich 30 dób tego samego typu dnia, liczona osobno dla każdego interwału (na jej
tle raportujemy `skill_score`).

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

**Walidacja:** walk-forward — każda doba prognozowana modelem trenowanym wyłącznie na
wcześniejszych dobach; MAE/RMSE vs prognoza PSE + `skill_score` vs klimatologia.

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
| `config.py` | fakty o danych i zwalidowany setup (jeden zestaw cech, jedna korekta — nic do wyboru z CLI): nazwy kolumn (w tym enumy SK), strefa czasowa, cache, cykl życia danych (ostateczna wartość SK ~D+4, lag publikacji `prognoza_d` ~30 min) + typowane obiekty konfiguracji CLI |
| `ml_config.py` | pokrętła modelowe: okna `n_history`, okno klimatologii (30), regularyzacja workday |
| `main.py` | CLI `backtest` / `train` / `predict` / `nowcast` / `publish` + zapis ramki do Mongo; cała logika siedzi w `utils/` |
| `config_models.py` | typowane obiekty: enumy nazw kolumn źródeł, konfiguracje CLI, `NowcastInputs` (zestaw źródeł śróddziennych) |

Pakiet `utils/`:

| plik | zawartość |
|---|---|
| `download_data.py` | pobieranie źródeł z MongoDB (PyXoog): SK, BPKD, PKD, PK5, CMB, RDN (ENTSO-E), fixing TGE, IDA, redoze; retry na wyścig uploadu GridFS (plik bieżącej doby bywa w trakcie zapisu) |
| `data_processing.py` | budowa tabeli cech: filtr „co było wiadome o 20:00", obsługa zmiany czasu, łączenie źródeł, cechy kalendarzowe, klimatologia, etykiety liczone na moment decyzji, wybór zestawu cech (`feature_columns`) |
| `model.py` | konstruktory modeli: `make_model` (HGBR D-1), `make_nowcast_model` (mały HGBR) + klasa-artefakt `D1Model` (fit/predict/save/load) |
| `backtesting.py` | walk-forward backtest D-1, budowa wierszy treningowych, metryki, `compare_to_baseline` (PSE + klimatologia), `build_honest_fold_records` (zwalidowana konfiguracja per typ dnia — wsad treningowy nowcastu) |
| `inference.py` | produkcyjne D-1: `train_models` (model per typ dnia), `forecast_day` (96 kwadransów z metadanymi decyzji), magazyn prognoz „tylko dopisywanie" (raz zapisana prognoza jest niezmienna) |
| `nowcast.py` | tabela nowcastu (interwał × uruchomienie), korekta Ridge per bucket leadu, walk-forward korekty (każdy fold niesie też nieskorygowane `y_pred_d1`, więc baseline nie wymaga osobnego przebiegu), `nowcast_live` (jeden dzień, także nierozliczony — „dzisiaj") i `nowcast_board` (redukcja do 1 wiersza na interwał) |
| `features.py` | wejścia: tabela point-in-time (z cache parquet), `prognoza_d`, migawki as-of BPKD/PK5, `build_nowcast_inputs` (jedno pobranie na przebieg), okno historii dobierane z typu dnia |
| `analysis.py` | przebiegi badawcze: `run_analysis` (backtest D-1 + porównanie z PSE), `run_nowcast_backtest` + raport MAE per lead i istotność dzień-do-dnia |
| `production.py` | przebiegi produkcyjne: `nowcast_for_date` (live D-1 + korekta jednego dnia) i `build_publish_frame` (4 warianty D-1, korekta osobno per wariant, forward-only) |
| `post_process.py` | kształtowanie ramki do bazy: 1 wiersz na interwał, kolumny `forecast_d1_<n>`/`nowcast_<n>`, kolumny wymagane przez PyXoog i Power BI, dtypy |



Podgląd live: **`SZk.ipynb`** — ustaw `SELECTED_DAY = "today"` (albo konkretną datę),
dostajesz tabelę 96 interwałów (nasza D-1, nasz nowcast, korekta, lead) i wykres plotly na
tle prognoz PSE i wartości rzeczywistej. Okno pobierania danych dobiera się automatycznie
z typu dnia (dzień roboczy ≈ 200 dni wstecz, weekend ≈ 225 — bo okna liczone są w dniach
*danego typu*). 

Publikacja: `python main.py publish today` — gęsta ramka (1 wiersz na interwał, 4 warianty D-1 + nowcast per wariant) leci do GridFS `xoog_operator`, pliki miesięczne. Interwały, które się zaczęły, zostają zamrożone (forward-only); `--dry-run` zapisuje ramkę do `data_cache/` bez zapisu do Mongo. Dataflow Power BI — w przygotowaniu.