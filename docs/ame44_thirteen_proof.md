# AME(4,4) — dowód dla 13 ustawień

**Twierdzenie.** Dla funkcjonału $B$ z testu `thirteen` najmniejszy i największy wynik lokalny oraz największy wynik kwantowy są równe

$$
\boxed{\min_{\mathcal L} B=-64,\qquad \max_{\mathcal L} B=-8,\qquad
       \max_{\mathcal Q} B=0.}
$$

Ostatnia równość obejmuje dowolne wymiary lokalne i pomiary POVM. Przy bazach z tego testu stan $|\psi\rangle$ z rozdziału 2 jest jedynym stanem maksymalizującym. Rozdział 4 określa, w jakiej klasie testów liczba 13 jest minimalna.

## 1. Oba krańce klasyczne

Strony A, B, C i D wybierają po jednym wejściu z $\{0,1,2\}$ i zwracają po jednym wyniku z $\{0,1,2,3\}$. Słowa zapisujemy w kolejności ABCD. Wiersze tablicy kar $w$ mają kolejność

```text
0000
1100 1010 1001 0110 0101 0011
2200 2020 2002 0220 0202 0022
```

Niech $X$ będzie tym zbiorem wejść. Cyfra na pozycji $64a+16b+4c+d$, licząc od zera, to $w_x(a,b,c,d)$ w pliku `experiment_inputs/ame44/loss13.txt`. Dla $r=(a,b,c,d)$ definiujemy

$$
C=\sum_{x\in X}\sum_r w_x(r)\,p(r\mid x),\qquad B=-C.
$$

Bierzemy sumę średnich z 13 ustawień. Każda próba wchodzi do mianownika. Nie dzielimy sumy przez 13.

**Redukcja do skończonego rachunku.** Każda strategia lokalna jest mieszaniną deterministycznych tabel odpowiedzi. Niech $z,u,v$ oznaczają cztery odpowiedzi stron odpowiednio na wejścia 0, 1 i 2. Każde słowo ma 256 możliwości. Dla pary $i,j$ niech $z[ij:t]$ zastępuje odpowiedzi tych dwóch stron przez ich cyfry z $t$. Oznaczmy przez $x^{ij}_k$ wejście z cyfrą $k$ na tej parze i zerami poza nią. Wtedy

$$
F_k(z,t)=\sum_{i<j} w_{x^{ij}_k}(z[ij:t]),\qquad
C(z,u,v)=w_{0000}(z)+F_1(z,u)+F_2(z,v).
$$

Przy ustalonym $z$ można osobno brać minimum lub maksimum po $u$ i $v$. Niech $m_k(z)=\min_t F_k(z,t)$ oraz $M_k(z)=\max_t F_k(z,t)$. Dokładny rachunek $2\cdot256^2$ sum po sześć cyfr daje dla wszystkich 256 słów $z$

$$
w_{0000}(z)+m_1(z)+m_2(z)=8,\qquad
\max_z [w_{0000}(z)+M_1(z)+M_2(z)]=64.
$$

**Osiągalność.** Tabela $(z,u,v)=(0000,0023,0100)$ daje $C=8$. Tabela $(0000,0100,0000)$ daje $C=64$. Wśród $4^{12}$ tabel odpowiednio 486 160 i 576 osiąga te wartości. Liniowość przenosi granice na wszystkie mieszaniny lokalne. Niezależny rachunek całkowitoliczbowy podaje `scripts/verify_ame44_thirteen.py`, funkcja `classical`.

## 2. Globalne maksimum kwantowe i suma kwadratów

Dla strony $j$ oznaczmy przez $E^{(j)}_{r_j|x_j}$ dodatnie efekty lokalnego POVM, które dla każdego wejścia sumują się do identyczności. Dla dowolnego stanu $\rho$ definiujemy

$$
P_{r|x}=\bigotimes_{j=1}^4 E^{(j)}_{r_j|x_j},\qquad
\widehat B=-\sum_{x,r} w_x(r)P_{r|x},\qquad
B=\operatorname{tr}(\rho\widehat B).
$$

**Certyfikat SOS.** Dla pomiarów projekcyjnych $P_{r|x}^2=P_{r|x}$. Wystarczy przyjąć $K_{xr}=\sqrt{w_x(r)}P_{r|x}$. Dla ogólnych POVM przyjmujemy

$$
K_{xr}=\sqrt{w_x(r)}\bigotimes_{j=1}^4 \sqrt{E^{(j)}_{r_j|x_j}}.
$$

W obu przypadkach zachodzi tożsamość operatorowa

$$
\boxed{\;0\,I-\widehat B=\sum_{x,r:\,w_x(r)>0}K_{xr}^{\dagger}K_{xr}\succeq 0.\;}
$$

Dla projektorów jest to wielomianowa suma kwadratów. Wersja z pierwiastkami wynika z dodatniości efektów. Żaden wybór stanu, wymiaru ani lokalnych pomiarów nie da $B>0$. Ta sama granica obowiązuje nawet dla dowolnych nieujemnych rozkładów warunkowych. Dla normalizacji $S=1+B/64$ otrzymujemy $0\le S_{\rm lok}\le7/8$ i $S_{\rm Q}\le1$. W tej normalizacji certyfikat dla $I-\widehat S$ to powyższa suma podzielona przez 64.

**Świadek osiągalności.** Zapiszmy $\oplus$ jako XOR na dwóch bitach. Dla $a,c,s\in\{0,1,2,3\}$ stan z notatek *AME44_Bell_notes.pdf*, równania (1) i (2), ma postać

$$
|\psi\rangle=\frac18\sum_{a,c,s} H_s[a,c]\,|a,a\oplus s,c,c\oplus s\rangle.
$$

W poniższych macierzach znaki oznaczają liczby $\pm1$. Indeksy zaczynają się od zera.

$$
H_0=\begin{pmatrix}+&-&-&+\\+&+&-&-\\-&+&-&+\\-&-&-&-\end{pmatrix}
\quad H_1=\begin{pmatrix}+&+&-&+\\-&-&-&+\\-&+&-&-\\-&+&+&+\end{pmatrix}
\quad H_2=\begin{pmatrix}-&-&-&+\\+&-&-&-\\-&+&-&-\\-&-&+&-\end{pmatrix}
\quad H_3=\begin{pmatrix}-&-&+&-\\+&+&+&-\\+&-&-&-\\+&-&+&+\end{pmatrix}.
$$

Każda strona mierzy dwa kubity w kolejności od starszego do młodszego. Wejścia 0, 1 i 2 oznaczają kolejno $ZZ$, $ZX$ oraz $X(-Y)$. Tylko D dla 2 stosuje wcześniej lokalną bramkę CZ. Bit wyniku 0 odpowiada wartości własnej $+1$. Dla poziomu $j=2h+l$ i wyniku $r=2q+p$ elementy wiersza pomiarowego na stronie $k$ wynoszą

$$
R_0(r,j)=\delta_{rj},\quad R_1(r,j)=\delta_{qh}(-1)^{pl}/\sqrt{2},\quad
R_2^{(k)}(r,j)=(-1)^{qh+pl+[k=D]hl} i^l/2 .
$$

Po przemnożeniu amplitudy przez $8\,2^{\sum_j x_j/2}$ wystarczy sumować zera i potęgi $i$ ze znakami $H_s$. Funkcje `amplitude` i `check_target` sprawdzają w liczbach całkowitych, że dla **wszystkich 1460 zdarzeń z dodatnią karą** część rzeczywista i urojona wynoszą zero. Zatem $C(\psi)=0$. Świadek osiąga granicę SOS, więc $\max_{\mathcal Q}B=0$.

## 3. Jednoznaczność przy ustalonych bazach

Niech $|\phi\rangle$ osiąga $B=0$ przy pomiarach z rozdziału 2. Każdy karany wiersz pomiarowy musi zerować $|\phi\rangle$, bo jego wkład do $C$ jest nieujemny.

**Krok 1.** Podzielmy słowo poziomów na cztery starsze bity $h$ oraz cztery młodsze bity $l$. Parzystość słowa oznacza parzystość liczby jedynek. W ustawieniu 1001 każdy wynik o nieparzystej sumie starszych bitów ma dodatnią karę. Pomiar zachowuje starsze bity, więc cały ten podzbiór amplitud znika. Dla parzystego $h$ ustawienie 0000 karze wszystkie wyniki z nieparzystym $l$. Zostaje $8\cdot 8=64$ słów z nośnika $|\psi\rangle$. Oznaczmy ich znaki przez $s_{h,l}=8\langle h,l|\psi\rangle$.

**Krok 2.** Ustalmy parzyste $h$ oraz dwa młodsze bity poza aktywną parą. Na nośniku pozostają dwa słowa $l,l'$ różniące się odwróceniem obu bitów pary. Dla każdego z wejść 1100, 1010, 1001 i każdego z $8\cdot4$ takich bloków istnieje karany wynik. Daje równanie $\alpha\phi_{h,l}+\beta\phi_{h,l'}=0$ z oboma współczynnikami niezerowymi. To samo równanie spełniają znaki $s_{h,l},s_{h,l'}$. Zatem

$$
\frac{\phi_{h,l}}{s_{h,l}}=\frac{\phi_{h,l'}}{s_{h,l'}}.
$$

Odwrócenia AB, AC i AD generują wszystkie parzyste zmiany młodszych bitów. W każdym sektorze pozostał jeden współczynnik $t_h$. Dla $|v_h\rangle=\sum_{l\;\mathrm{parzyste}}s_{h,l}|h,l\rangle$ mamy

$$
|\phi\rangle=\sum_{h\;\mathrm{parzyste}}t_h|v_h\rangle.
$$

**Krok 3.** Podstawienie wzorów na $R_x$ daje dla każdego z siedmiu poniższych karanych zdarzeń dokładnie dwa niezerowe wkłady sektorów. Są przeciwne, bo wiersz zeruje $|\psi\rangle$. Każdy wymusza więc $t_h=t_{h'}$.

| Wejście | Wynik | Sektor $h$ | Sektor $h'$ |
|:---:|:---:|:---:|:---:|
| 2200 | 0011 | 0000 | 1100 |
| 2020 | 0111 | 0000 | 1010 |
| 0220 | 1001 | 0000 | 0110 |
| 2002 | 0022 | 0011 | 1010 |
| 2200 | 0233 | 0011 | 1111 |
| 2020 | 0333 | 0101 | 1111 |
| 0220 | 3023 | 1001 | 1111 |

Te siedem krawędzi łączy wszystkie osiem sektorów. Wszystkie $t_h$ są równe. Po normalizacji $|\phi\rangle=e^{i\theta}|\psi\rangle$. Stan mieszany osiągający zero także musi mieć nośnik w tym jednowymiarowym jądrze. Funkcja `check_sectors` weryfikuje warunki tabeli.

**Zakres.** Wartość maksymalna jest globalna. Dowód jednoznaczności używa konkretnych macierzy pomiarów. Sam wynik nie daje samocertyfikacji przy nieznanych urządzeniach. Ponadto $S$ nie jest wiernością stanu.

## 4. Kiedy 13 ustawień jest konieczne

Ustalmy stan i trzy bazy każdej strony z rozdziału 2. Dopuszczamy dowolny podzbiór $3^4=81$ wejść i dowolną liniową punktację wyników. Maksimum algebraiczne oznacza tu sumę najwyższych punktacji po jednej dla każdego wejścia, przy niezależnej normalizacji rozkładów.

**Twierdzenie.** Jeżeli stan docelowy ma osiągać takie maksimum i przekraczać granicę lokalną, potrzeba co najmniej 13 wspólnych ustawień. Test z rozdziału 1 osiąga to minimum.

**Dowód.** Dla dowolnej deterministycznej strategii $f=(z,u,v)$ niech $F_f$ oznacza zbiór tych wejść, przy których wynik strategii ma dokładnie zerowe prawdopodobieństwo na stanie docelowym. Poza $F_f$ ten wynik musi dostawać maksymalną liczbę punktów. W przeciwnym razie rozkład docelowy nie osiągałby maksimum algebraicznego. Jeżeli zbiór mierzonych wejść omija $F_f$, strategia lokalna osiąga to samo maksimum.

Tabela podaje 13 strategii. Każde słowo $z,u,v$ zawiera odpowiedzi ABCD na jedno wejście lokalne. Ostatnia kolumna podaje **pełny** zbiór $F_f$ wśród wszystkich 81 możliwości. Funkcja `failure_sets` sprawdza każdą z $13\cdot81$ amplitud całkowitoliczbowo.

| $z$ | $u$ | $v$ | $F_f$ |
|:---:|:---:|:---:|:---:|
| 0001 | 0101 | 0020 | 0000 |
| 0213 | 0313 | 0300 | 1100 |
| 1010 | 0100 | 0120 | 1010 |
| 0132 | 0032 | 0033 | 1001 |
| 0110 | 0100 | 0122 | 0110 |
| 1230 | 0221 | 0003 | 0101 |
| 1302 | 0313 | 0312 | 0011 |
| 0022 | 0032 | 0020 | 2200 |
| 0202 | 0313 | 0211 | 2020 |
| 0022 | 0032 | 0121 | 2002, 2102 |
| 0220 | 0221 | 0333 | 0220 |
| 0022 | 0032 | 0120 | 0202, 0212 |
| 0202 | 0313 | 0201 | 0022, 1022 |

Zbiory $F_f$ są parami rozłączne. Każde wybrane ustawienie eliminuje najwyżej jedną z tych 13 strategii. Potrzeba więc co najmniej 13 ustawień. W szczególności po usunięciu dowolnego wiersza z bieżącego testu pewna strategia lokalna uzyskuje zero kar.

**Ograniczenia.** Inne bazy, inne stany lub wymaganie maksimum kwantowego poniżej algebraicznego zmieniają problem. Test z sześcioma obwodami korzysta z innych baz i nie osiąga maksimum algebraicznego.

**Odtworzenie.** W katalogu głównym repozytorium lub rozpakowanego pakietu wykonaj poniższe polecenie. Wystarczy standardowy Python 3.11 lub nowszy i plik z karami.

```text
python -I -S scripts/verify_ame44_thirteen.py
```
