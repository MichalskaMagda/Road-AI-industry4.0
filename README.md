# Road AI — szkielet projektu

Mały, działający punkt startowy do eksperymentów z uczeniem ze wzmocnieniem
w `highway-env`: Merge, Exit, DQN i PPO. Główne moduły są rozdzielone tak,
żeby można było rozwijać środowisko, algorytmy i ewaluację równolegle.

```text
src/road_ai/
  config.py       wspólna konfiguracja eksperymentu i scenariuszy
  environment.py  tworzenie środowiska highway-env
  custom_envs.py  dostosowane środowiska Merge i Exit
  agents.py       wybór DQN/PPO
  training.py     trening i zapis modelu
  evaluation.py   ewaluacja epizodów, zapis CSV i nagrywanie MP4
  __main__.py     komendy train/evaluate
tests/            testy niezależne od ciężkich bibliotek RL
runs/             lokalne modele i wyniki (ignorowane przez Git)
```

Wspólny przepływ danych to `ExperimentConfig` → środowisko i agent → model
w `runs/models/` → metryki epizodów w plikach CSV pod `runs/`. Zmiany
parametrów scenariuszy wprowadzajcie w jednym miejscu: `config.py`.

## Instalacja (Windows)

Wymaga Pythona 3.10+ (zalecany 3.11). Po sklonowaniu repozytorium i
zainstalowaniu Pythona uruchom w katalogu projektu:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Skrypt tworzy lokalne `.venv` i instaluje zależności z `requirements.txt`.
Nie trzeba aktywować środowiska — polecenia można uruchamiać bezpośrednio:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m road_ai train --scenario merge_light --algorithm dqn
.\.venv\Scripts\python.exe -m road_ai evaluate --scenario merge_light --algorithm dqn --episodes 1 --render
.\.venv\Scripts\python.exe -m road_ai evaluate --scenario merge_light --algorithm dqn --episodes 1 --record-video
```

W razie potrzeby środowisko można aktywować przez
`.\.venv\Scripts\Activate.ps1`.

Przykładowy trening i ewaluacja:

```powershell
python -m road_ai train --scenario merge_light --algorithm dqn
python -m road_ai evaluate --scenario merge_light --algorithm dqn --episodes 1 --render
```

Ewaluacja domyślnie ładuje model odpowiadający scenariuszowi, algorytmowi
i seedowi z treningu. Podaj te same parametry treningu, w tym `--timesteps`,
`--seed` i `--no-see-behind`, jeśli były zmienione. Użyj `--help`, aby zobaczyć
dostępne opcje.

`--record-video` nagrywa każdy epizod ewaluacji do osobnego pliku MP4 w
unikalnym podfolderze `runs/videos/`. Nie łącz tej opcji z `--render`.
Katalog `runs/` jest ignorowany przez Git, więc modele, CSV i nagrania
pozostają lokalne; każdy członek zespołu może wygenerować własne pliki.

W scenariuszach Merge agent jest kontrolowanym pojazdem na pasie rozbiegowym.
Sukces oznacza bezkolizyjne wjechanie na pas autostrady w strefie łączenia.
Nagroda jest terminalna: `+1` za sukces, `-1` za kolizję lub koniec rampy bez
wjazdu; szybkość i długość epizodu są raportowane osobno. Po zmianie tej
definicji wcześniejsze checkpointy Merge nie są używane: nowe trafiają do
podfolderu `ego-on-ramp-v1`.

Ewaluacja scenariusza Exit nie wystawia obecnie osobnego pola sukcesu w CSV.
Wyniki `full` i `jam` również pozostają bez zdefiniowanego kryterium sukcesu.

Scenariusze odzwierciedlają raport: `merge_light`, `merge_dense`,
`exit_light`, `exit_dense`, `full` i `jam`. Początkowe liczby pojazdów i
długości odcinków są w `config.py`; to wartości robocze, bo raport podaje
różnice względne, nie dokładne parametry. `full` i `jam` na razie używają
standardowego `highway-v0`; pełny scenariusz łączący manewry wymaga później
własnego środowiska. Wartości długości rampy i natężenia ruchu są punktami
startowymi do uzgodnienia z raportem i zespołem.
