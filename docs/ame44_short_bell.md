# AME(4,4) — krótkie testy Bella

**Na pierwszy eksperyment wybrałbym 13 obwodów.** Każda strona wybiera jedną z trzech baz. Dla zadanych baz tylko stan docelowy osiąga maksimum. Odczyt dodaje po jednej bramce CZ w trzech obwodach. Jeśli priorytetem jest minimalna liczba ustawień, wystarczą cztery obwody CHSH. Dwa dodatkowe obwody pozwalają wyróżnić stan docelowy.

Badany stan to `ame44_bell` z równań (1) i (2) w *AME44_Bell_notes.pdf*. Ma 64 amplitudy ±1/8. Stan `ame44` nad GF(4) ma 16 niezerowych amplitud i wymaga osobnego badania. Funkcja `target()` w [skrypcie](../scripts/search_ame44_bell.py) zawiera wszystkie znaki. [Obwód referencyjny](../experiment_inputs/ame44/canonical.qpy) pochodzi z lokalnego eksperymentu `ame44_bell/baseline`. Ma 8 kubitów, kodowanie kanoniczne i 18 CZ przed odczytem.

**Niestabilizatorowość.** W kodowaniu kanonicznym spośród wszystkich iloczynów Pauliego na ośmiu kubitach tylko cztery mają wartość oczekiwaną o module 1. Są to identyczność oraz $(IZ)^{\otimes 4}$, $(ZI)^{\otimes 4}$ i $(ZZ)^{\otimes 4}$. Dla czystego stanu stabilizatorowego byłoby ich $2^8=256$. [Test](../tests/test_bell_ame44_projector.py) sprawdza ten warunek na pełnym rozkładzie projektora. [Metadane](../experiment_inputs/ame44/provenance.json) podają pochodzenie i sumy kontrolne danych wejściowych.

## Co dają poszczególne testy

Jedno ustawienie wspólne to jedna czwórka lokalnych baz ABCD i jeden obwód logiczny. Każdy obwód można wielokrotnie wykonać. Wszystkie próby wchodzą do mianownika. Nie ma adaptacji baz ani postselekcji.

| Test | Obwody | Bazy A/B/C/D | Granica lokalna L | Wynik stanu Q | Próg widoczności | Dodatkowe CZ na obwód |
|---|---:|---|---:|---:|---:|---:|
| `bell5_subset` | 4 | 2/1/1/2 | 4 | 4,25 | 80,0000% | 0 |
| `chsh` | 4 | 2/2/1/1 | 2 | 2√2 | 70,7107% | 0 |
| `six` | 6 | 3/3/3/2 | 2 | 2√2 | 72,6732% | 0 |
| `binary` | 9 | 2/2/2/2 | 0 | 0,0451211 | 54,7924% | 4 |
| `thirteen` | 13 | 3/3/3/3 | −8 | 0 | 66,6123% | 0–1 |
| `symmetric` | 33 | 3/3/3/3 | 0 | 0,164153 | 51,1490% | 4 |
| `robust` | 343 | 5/5/5/5 | 0 | 1 008 003,976 | 49,8008% | 4–7 |
| Projektor, `bell5` | 581 | 5/5/5/5 | 1/2 | 1 | 49,8039% | 0–4 |
| Projektor, `bell15` | 3363 | 15/15/15/15 | 9/16 | 1 | 56,0784% | 0 |

Dwa ostatnie wiersze pochodzą z notatek. W `bell15` liczymy osobne konfiguracje dla każdego korelatora, nawet jeśli część obrotów fizycznych się powtarza. Koszty bramek dotyczą obwodów logicznych sprzed trasowania. Wyniki Q mają różne normalizacje. Dla mieszaniny ρ(v) = v|ψ⟩⟨ψ| + (1−v)I/256 i wyniku W na I/256 naruszenie wymaga **v > (L−W)/(Q−W)**. Mniejszy próg oznacza większą tolerancję na biały szum.

Każdy z siedmiu planów sprawdzono na wszystkich deterministycznych odpowiedziach lokalnych. Wynik powyżej L wyklucza model w pełni lokalny. Dla `six` i `thirteen` znamy globalne maksimum kwantowe. Przy ustalonych bazach stan maksymalizujący jest jedyny. Te wyniki nie dowodzą samocertyfikacji przy nieznanych pomiarach ani autentycznej czterostronnej nielokalności. Na jednym procesorze trzeba osobno ocenić przesłuchy i zależności między stronami. Brak dowodu globalnej optymalności wyszukiwania.

## Plan i odtworzenie eksperymentu

Równoległe poszukiwania objęły pokrycie projektora, podzbiory `bell5`, lokalizację splątania, pomiary binarne i redukcję liczby zdarzeń. Osobno badaliśmy warunek jednoznacznego maksimum i koszt statystyczny. Selekcja obejmowała sprawdzenie granicy lokalnej, rozkładu idealnego i wartości dla białego szumu. Skrypty odtwarzają wybrane testy, przeszukiwanie dwóch dodatkowych baz wspólnych i optymalizację wag dla 13 obwodów.

W katalogu głównym repozytorium wykonaj polecenia w środowisku projektu.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/search_ame44_bell.py --search --visibility 0.8
python scripts/search_ame44_bell.py --optimize-loss
python -I -S scripts/verify_ame44_thirteen.py
python scripts/verify_ame44_projector.py --assignments
python scripts/ame44_circuits.py artifacts/ame44_short
python -m pytest -q tests/test_bell_ame44_short.py tests/test_bell_ame44_projector.py tests/test_bell_ame44_thirteen.py
```

[Generator](../scripts/ame44_circuits.py) nie wysyła zadań na QPU. Zapisuje po jednym `circuits.qpy` i `settings.json` na test. Sprawdza lokalne zmiany bazy i wszystkie 256 prawdopodobieństw każdego obwodu. Kolejność obwodów odpowiada polu `rows`. Wewnątrz strony najpierw podajemy oś starszego bitu. Symbol `y` oznacza −Y. Symbol `joint` oznacza CZ, a następnie pomiar X i −Y. Strona A zajmuje kubity 0 i 1. Indeks wyniku Qiskit to a + 4b + 16c + 64d.

Przygotuj plik JSON zawierający listę słowników zliczeń po jednym na obwód. Kluczem jest ośmiobitowy napis Qiskit, np. `"11100100"` dla (a,b,c,d) = (0,1,2,3). Wartością jest liczba wystąpień. Dla każdego obwodu oblicz średnią jego wag. Dodaj te średnie bez dzielenia przez liczbę obwodów. Dla 13 obwodów wynik powyżej −8 oznacza przekroczenie granicy lokalnej. Równoważnie suma średnich dodatnich kar musi być mniejsza niż 8.

```bash
python scripts/ame44_circuits.py artifacts/ame44_short/thirteen --counts counts.json
```

### Ile powtórzeń

Przy niezależnych próbach, równych liczbach powtórzeń n i wagach wₓ dla całego wyniku ustawienia x wariancja sumy średnich wynosi Σₓ Var(wₓ)/n. Liczenie wariancji całego wiersza zachowuje kowariancje między korelatorami. Dla v = 0,8 poniższe liczby dają oczekiwane przekroczenie granicy o co najmniej pięć błędów standardowych w tym modelu.

| Test | Powtórzenia na obwód | Łącznie |
|---|---:|---:|
| `thirteen` | 61 | 793 |
| Projektor, `bell5` | 2 | 1 162 |
| `chsh` | 986 | 3 944 |
| `six` | 1 383 | 8 298 |
| `binary` | 6 120 | 55 080 |
| `robust` | 214 | 73 402 |
| `symmetric` | 2 735 | 90 255 |

Dla `bell5` każdy korelator trójstronny przypisano do pierwszego zgodnego wiersza w porządku leksykograficznym. Przy v = 0,8 test `bell5_subset` leży dokładnie na granicy. Prognoza pomija błędy odczytu i bramek, dryf oraz koszt zmiany obwodu. Nie daje gwarancji istotności statystycznej ani wartości p w teście Bella. Przed pomiarem wybierz test i sposób analizy. Do potwierdzenia po selekcji użyj niezależnych danych.

## 13 obwodów z jednoznacznym maksimum

[Dowód i certyfikat SOS](ame44_thirteen_proof.md) dają dokładny przedział lokalny od −64 do −8 i globalne maksimum kwantowe 0. Dla tego stanu i tych trzech baz na stronę 13 to minimum wśród testów osiągających maksimum algebraiczne z naruszeniem granicy lokalnej. [Weryfikator](../scripts/verify_ame44_thirteen.py) sprawdza dowód na liczbach całkowitych, niezależnie od Qiskit i solvera.

W każdej stronie wejście 0 oznacza ZZ, wejście 1 oznacza ZX. Wejście 2 stosuje X na starszym kubicie i −Y na młodszym. Tylko D przy wejściu 2 wykonuje przed tym pomiarem CZ wewnątrz strony. Wiersze mają kolejność

```text
0000
1100 1010 1001 0110 0101 0011
2200 2020 2002 0220 0202 0022
```

[Tablica kar](../experiment_inputs/ame44/loss13.txt) zawiera 13 wierszy. Każda cyfra to kara dla jednego wyniku w porządku **64a + 16b + 4c + d**, od indeksu 0. Eksporter sam odwraca kolejność osi do indeksu Qiskit. Wagi wyniku Bella są ujemnymi karami.

1. Pozwól na nieujemne kary tylko dla zdarzeń o zerowej amplitudzie na stanie docelowym. Stan osiąga zero, więc żadna realizacja kwantowa nie może uzyskać więcej.
2. Ustal deterministyczne wyniki czterech pomiarów ZZ. Dla każdej z dwóch grup po sześć wierszy pozostało 256 możliwych tabel odpowiedzi. Grupy dzielą tylko ZZ. Można niezależnie minimalizować ich kary.
3. W programie liniowym zminimalizuj sumę kar dla wszystkich zdarzeń przy minimalnej karze lokalnej co najmniej 1. Użyj dwóch zmiennych pomocniczych na każdą czwórkę wyników ZZ jako dolnych ograniczeń kar grup.
4. Przemnóż rozwiązanie przez 8. Sprawdź całkowite wagi na wszystkich 4¹² = 16 777 216 strategiach. Minimalna kara wynosi 8. Suma kar w tablicy wynosi 6134, więc próg to 1−2048/6134 = 2043/3067.
5. Ułóż w macierz iloczynowe wektory wierszowe dla 1460 zdarzeń z dodatnią karą. Usuń wspólne czynniki normalizacyjne każdego wiersza. Pozostają elementy 0, ±1 i ±i. Każdy wiersz zeruje wektor stanu.

Redukcja modulo 65537 z i = 256 daje rząd 255. Jest to dolna granica rzędu nad liczbami zespolonymi, bo niezerowy minor modulo liczby pierwszej jest niezerowy również przed redukcją. Wektor docelowy w jądrze daje górną granicę 255. Zatem jądro jest jednowymiarowe. Każdy stan osiągający zero ma nośnik w tym jądrze. Numeryczna luka między dwiema najwyższymi wartościami własnymi operatora wynosi 0,93152 w jednostkach tej tabeli.

## Cztery obwody CHSH i dwa dodatkowe pomiary

C i D w czterech wierszach CHSH używają ZZ. A wybiera Z lub X na młodszym kubicie, B wybiera (Z+X)/√2 lub (Z−X)/√2. Obie strony mierzą starszy kubit w Z. Wybory oznaczamy x,y ∈ {0,1}. Litery a,b,c,d oznaczają dwubitowe wyniki. Indeksy 0 i 1 oznaczają odpowiednio młodszy i starszy bit.

Dla s = c ⊕ d, u = 2a₁, zdefiniuj r = Hₛ[u,c] Hₛ[u+1,c] ze znaków w `target()`. Niech f = c₀(a₁ ⊕ b₁ ⊕ s₁). Punktacja pojedynczej próby wynosi

```text
(−1)^(a₀ + b₀ + f + xy) × { (−1)^s₀  dla x=0
                             r        dla x=1 }
```

Przy ustalonych c,d znak od f rozkłada się na czynnik A i czynnik B. Każda gałąź daje standardowe granice CHSH, lokalną 2 i kwantową 2√2. Rozkład c,d nie zależy od x,y w modelu lokalnym ani kwantowym. Wszystkie gałęzie wchodzą do wyniku. Na stanie docelowym f = 0. Przy ustalonych starszych bitach i c,d młodsze bity tworzą parę Bella z odpowiednią parzystością i fazą r.

Wariant `six` odejmuje 1/4 prawdopodobieństwa wyniku zabronionego w każdym z dwóch dodatkowych wierszy. Są to (XZ, XX, ZX, ZZ) i (ZX, XX, XX, XX), odpowiednio 144 i 64 zabronione wyniki. Wybrano je spośród 17 dopuszczalnych par z jednowymiarowym jądrem w przeszukanej rodzinie. Kryterium stanowiła największa luka po ograniczeniu do maksymalnej podprzestrzeni CHSH. Współczynnik 1/4 to wybór eksperymentalny.

Kary są nieujemne. Strategia samych zer nadal daje 2, a stan docelowy nadal daje 2√2. Dla zadanych pomiarów każdy blok określony przez a₁,b₁,c,d ma jeden maksymalny wektor CHSH. W bloku operator jest sumą ZZ i XX ze znakami, razy √2. Funkcja `chsh_space()` podaje 64 takie wektory. Macierz zabronionych wyników na tych kolumnach ma rząd 63 modulo 65537. Jak w teście 13 obwodów, zostaje dokładnie jedna prosta stanów. Luka pełnego operatora wynosi około 0,02614.

## Krótkie zapisy współczynników

- `bell5_subset` korzysta z istniejących wierszy 1111, 1113, 3111, 3113 numerowanych od 1. Punktację podaje funkcja o tej samej nazwie.
- W `binary` niech eᵢ ma jedną jedynkę na pozycji i, a mᵢ jeden minus na tej pozycji. Wynik to 2P(++++|1111) − Σᵢ P(++++|eᵢ) − Σᵢ P(mᵢ|1111−eᵢ) ≤ 0. Plus oznacza projekcję na znormalizowany wektor (1,0,√2,sᵢtₓ), gdzie s = (1,−1,1,1), t₀ = 1,20669010 i t₁ = −0,19858246. Jeśli lokalna strategia uzyskuje dodatni składnik, k minusów dla 0000 daje k kar z drugiej sumy. Dla k = 0 lub 1 pierwsza suma daje jeszcze 4 lub 1. Zawsze są co najmniej dwie kary.
- W `symmetric` i `robust` użyj u = (1,0,√2,0)/√3 oraz wᵢ = (0,0,0,sᵢ). Każde słowo oznacza sumę po różnych permutacjach stron. Cyfra 0 pomija wynik strony. Wybór zgodnego wiersza dla marginesu następuje przed pomiarem.
- W `symmetric` cyfry 1–3 oznaczają projekcje na znormalizowane u + t wᵢ dla t = 0,11, 0,85 i −0,4. Siedem wag to 0113 (−1), 1113 (+1), 1122 (−2), 1123 (+1), 1133 (+1), 2223 (−1) i 3333 (−2).
- W `robust` cyfry 1 i 2 oznaczają dwa wyniki jednej bazy (u ± wᵢ)/√2. Dopełnienie daje trzeci wynik. Cyfry 3–6 oznaczają projekcje dla t = 6/13, −6/13, 1/7 i −1/7. Po usuwaniu grup ustawień i ponownej optymalizacji pozostają [62 wagi](../experiment_inputs/ame44/robust.json). Weryfikacja obejmuje 48⁴ strategii. Próg 317898837705069140625/638341399053327194888 leży zaledwie 0,00317 punktu procentowego poniżej 127/255. Zysk praktyczny to głównie 238 mniej ustawień.

## Gdy potrzebna jest wierność z pełnego projektora

[Weryfikator](../scripts/verify_ame44_projector.py) odtwarza 2547 pełnych i 816 trójstronnych korelatorów. Dla rozłącznych trójek Pauliego przeszukanie 6⁴ kombinacji daje minimum 545 ustawień. Dla rozkładów (0,0,2,2) granica lokalna według tabeli 2 z notatek wynosi 33/64. Skrypt sprawdza strategię osiągającą tę wartość. Dla rozkładów (3,1,4,5) odpowiednie liczby wynoszą 581 i 1/2.

Przy zaufanych bazach można dopuścić nakładanie się trójek. [Plan 251](../experiment_inputs/ame44/projector.json) odtwarza cały projektor. Wagi certyfikatu sumują się do 17760. Żadne z 15⁴ wspólnych ustawień Pauliego nie pokrywa wagi większej niż 72. W tej rodzinie potrzeba zatem co najmniej 247 ustawień. Dokładne minimum pozostaje otwarte.

**Nie stosuj granicy 1/2 do planu 251.** Dla tego przypisania znana strategia lokalna osiąga 311/512. To dolne ograniczenie maksimum lokalnego. Model lokalny może przypisać temu samemu Pauliemu różne znaki w różnych bazach. Krótsze testy Bella z tabeli również mają własne granice. Ich wyniki nie są wiernością z pełnego projektora.
