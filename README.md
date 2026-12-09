# ZedMesh — scanner 3D com a câmera ZED 2i

O ZedMesh transforma uma câmera estéreo **Stereolabs ZED 2i** em um scanner 3D de mão.
Você anda (ou gira) em volta do objeto/ambiente, o programa rastreia a posição da câmera e funde
as imagens de profundidade em uma malha 3D colorida, pronta para abrir no **Blender**, **MeshLab**,
**Fusion 360**, fatiadores de impressão 3D etc. (arquivos **PLY**, **OBJ** e **STL**).

---

## Início rápido

1. Ligue a ZED 2i **direto em uma porta USB 3 (azul)** do PC (não use hub USB 2.0 — veja *Limitações*).
2. Dê dois cliques em **`scan_objeto.bat`** (objetos pequenos/médios) ou **`scan_ambiente.bat`** (cômodos).
3. Na janela **ZedMesh**, aperte **ESPAÇO** para começar e ande devagar em volta do objeto.
4. Aperte **F** (ou **ENTER**) para finalizar. Os arquivos ficam em `scans\AAAAMMDD_HHMMSS_<preset>\`.
5. Abra o `modelo.ply` no Blender/MeshLab (ou rode `python -m zedmesh view scans\...\modelo.ply`).

Pelo terminal (PowerShell), na pasta do projeto:

```powershell
python -m zedmesh info                       # testa a câmera
python -m zedmesh scan --preset objeto       # scan de objeto
python -m zedmesh scan --preset ambiente     # scan de ambiente
python -m zedmesh process scans\<pasta>      # pós-processa de novo um scan
python -m zedmesh view scans\<pasta>\modelo.ply
```

---

## Instalação / verificação

Pré-requisitos (já presentes neste PC):

- Windows 10/11, placa NVIDIA com driver atualizado.
- **ZED SDK 5.x** (instalado em `C:\Program Files (x86)\ZED SDK`) com CUDA.
- **Python 3.10+** (testado com 3.12) e o módulo `pyzed`. O `pyzed` **não vem do PyPI**: ele é instalado
  pelo script do SDK:
  ```powershell
  python "C:\Program Files (x86)\ZED SDK\get_python_api.py"
  ```
- Demais bibliotecas:
  ```powershell
  python -m pip install -r requirements.txt
  ```

Verificação rápida:

```powershell
python -c "import pyzed.sl as sl, open3d, cv2, numpy; print('ok', open3d.__version__, cv2.__version__)"
python -m zedmesh info
```

O `info` lista as câmeras conectadas, abre a câmera e mostra qual resolução e modo de profundidade
funcionaram, além dos parâmetros intrínsecos. Se ele funciona, o scan também vai funcionar.

> Só **um programa por vez** pode usar a câmera. Feche o ZED Explorer, ZED Depth Viewer etc. antes.

---

## Como fazer um bom scan

A ZED mede profundidade por **visão estéreo** (como os nossos dois olhos): ela precisa de **textura**
e **luz** para enxergar. Dicas:

- **Iluminação**: ambiente bem iluminado e difuso (luz do dia indireta é ótima). Evite sombras duras
  e contraluz (janela atrás do objeto).
- **Superfícies com textura**: paredes lisas brancas, objetos de cor única e sem desenho dão buracos.
- **Evite** objetos **brilhantes/espelhados**, **transparentes** (vidro, acrílico) e **muito pretos** —
  a câmera não consegue medir. Truque: pó/spray fosco (talco, spray de revelador) ou fita crepe.
- **Distância**: para objetos, mantenha **30–100 cm** do objeto. Muito perto (< 25 cm) a ZED não mede.
  O painel mostra a distância no centro da imagem e pinta de verde o que está dentro da faixa do preset.
- **Movimento lento e contínuo**: sem trancos, sem girar rápido. Pense em "câmera lenta".
- **Dê a volta completa (360°)** em torno do objeto, depois mais uma volta por cima (ângulo de ~45°).
  Você pode pausar (ESPAÇO), reposicionar e continuar.
- **Ajude o rastreamento**: coloque o objeto sobre uma superfície **com textura** (jornal, revista,
  toalha estampada). Mesa lisa faz o rastreamento se perder. Depois o pós-processamento pode remover
  o plano da mesa (`--remove-plane`).
- Se aparecer **"Rastreamento perdido - volte devagar"** (em vermelho), volte para uma posição que a câmera
  já viu e espere ficar **OK**. Enquanto o rastreamento não está OK, **nada é integrado** (o modelo não
  fica estragado).
- Girar o objeto em cima de uma mesa giratória **não funciona** bem: o rastreamento acompanha a cena
  inteira, não o objeto. Mova a câmera, não o objeto.

---

## Presets

| Preset     | Uso                                   | Motor                          | Faixa de profundidade | Voxel / resolução | Pós-processamento padrão          |
|------------|---------------------------------------|--------------------------------|-----------------------|-------------------|-----------------------------------|
| `objeto`   | objetos pequenos/médios (caneca, peça, sapato) | TSDF (Open3D)          | 0,25 – 1,2 m          | 3 mm              | mantém maior pedaço, ≤ 300 mil triângulos |
| `pessoa`   | busto / corpo inteiro                 | TSDF (Open3D)                  | 0,4 – 2,5 m           | 6 mm              | mantém maior pedaço, ≤ 300 mil triângulos |
| `ambiente` | cômodos, salas, áreas grandes          | Mapeamento espacial da ZED (SDK) | 0,3 – 6,0 m         | 2 cm              | ≤ 500 mil triângulos; gera também OBJ com textura |

Os valores podem ser trocados na linha de comando:

```powershell
python -m zedmesh scan --preset objeto --min-depth 0.3 --max-depth 0.8 --voxel 0.002 --name caneca
```

Voxel menor = mais detalhe, mas mais memória e mais ruído. Para objetos muito pequenos, 2 mm é o limite
prático da ZED 2i.

---

## Teclas (janela "ZedMesh")

| Tecla             | Ação                                                                 |
|-------------------|----------------------------------------------------------------------|
| **ESPAÇO**        | iniciar / pausar a captura                                           |
| **R**             | reiniciar (zera o rastreamento e apaga a reconstrução)               |
| **F** ou **ENTER**| finalizar e salvar                                                   |
| **D**             | mostrar/esconder o mapa de profundidade                              |
| **Q** / **ESC** (2×) | sair **sem salvar** (aperte duas vezes em até 3 s para confirmar) |
| **Ctrl+C** (terminal) | interrompe e **salva** o que já foi capturado                    |
| Fechar a janela (X) | finaliza e **salva**                                               |

Painel de status: estado (AGUARDANDO / CAPTURANDO / PAUSADO), rastreamento, quadros integrados, FPS,
faixa de profundidade e distância no centro, fila de integração / quadros descartados, tempo.
A janela **ZedMesh - 3D** mostra o modelo sendo construído ao vivo (pode desligar com `--no-3d`;
fechar essa janela não interrompe o scan).

---

## Arquivos gerados

Em `scans\AAAAMMDD_HHMMSS_<preset ou --name>\` (ou na pasta de `--out`):

| Arquivo             | Conteúdo                                                                                   |
|---------------------|--------------------------------------------------------------------------------------------|
| `raw_mesh.ply`      | malha bruta, sem limpeza, no sistema da câmera (Y para baixo, Z para frente). Use para reprocessar. |
| `modelo.ply`        | malha final com **cores por vértice** e normais (melhor para Blender/MeshLab)             |
| `modelo.obj`        | malha final (OBJ com cores por vértice — nem todo programa lê as cores)                    |
| `modelo.stl`        | malha final sem cores (impressão 3D / CAD)                                                 |
| `zed_textured.obj` (+ `.mtl` e imagem) | só no preset `ambiente`: malha do SDK da ZED com **textura de imagem**, no sistema da câmera (Y para baixo) |
| `scan.json`         | resumo: preset, câmera, quadros, tempo, arquivos, número de vértices/triângulos           |

Os arquivos `modelo.*` são exportados com **Y para cima** (padrão do Blender na importação de PLY/OBJ com
"Y Forward/Up" e do MeshLab) e em **metros**.

---

## Pós-processamento

O scan já faz um pós-processamento automático (desligue com `--no-post`). Para refazer com outras opções,
use `process` com a pasta do scan (ele usa o `raw_mesh.ply`) ou arrastando o arquivo/pasta em cima de
**`processar.bat`**:

```powershell
# limpeza padrão do preset
python -m zedmesh process scans\20261208_153000_objeto

# objeto para impressão 3D: superfície fechada (Poisson), sem a mesa, em milímetros, só STL
python -m zedmesh process scans\20261208_153000_objeto --poisson --remove-plane --scale 1000 --formats stl

# mais detalhe no Poisson e suavização leve
python -m zedmesh process scans\...\raw_mesh.ply --poisson --poisson-depth 10 --smooth 5

# malha leve para web/jogos
python -m zedmesh process scans\... --target-tris 50000 --formats obj,ply

# ambiente: sem descartar pedaços soltos, fechando buracos pequenos
python -m zedmesh process scans\..._ambiente --no-keep-largest --fill-holes
```

| Opção | Efeito |
|-------|--------|
| `--preset NOME` | padrões de outro preset (por padrão usa o do `scan.json`) |
| `--keep-largest` / `--no-keep-largest` | mantém só o maior pedaço conectado (remove "sujeira" flutuando) |
| `--remove-plane` / `--no-remove-plane` | remove o plano dominante (mesa, chão) |
| `--poisson`, `--poisson-depth N` | reconstrói superfície fechada (sem buracos); N maior = mais detalhe (9 padrão, 10–11 lento) |
| `--smooth N` | suavização Taubin (N iterações; 3–10 é razoável) |
| `--target-tris N` | reduz para ~N triângulos (0 = não reduz) |
| `--fill-holes` | tenta fechar buracos pequenos |
| `--scale S` | escala na exportação (1000 = milímetros) |
| `--no-y-up` | mantém o sistema da câmera (Y para baixo) |
| `--formats ply,obj,stl` | formatos gerados |
| `--out PASTA` | pasta de saída (padrão: `processado_AAAAMMDD_HHMMSS` ao lado da entrada) |

> Processe o `raw_mesh.ply`, não o `modelo.ply`: o `modelo.*` já foi girado para Y para cima, e
> processá-lo de novo giraria mais uma vez (ou use `--no-y-up`).

### Gravar agora, processar depois (SVO)

```powershell
# grava o vídeo estéreo enquanto escaneia
python -m zedmesh scan --preset objeto --record scans\caneca.svo2
# reprocessa o vídeo depois (com outro voxel, por exemplo), sem a câmera
python -m zedmesh scan --preset objeto --svo scans\caneca.svo2 --voxel 0.002 --headless
```

Com `--svo` a captura começa sozinha e termina no fim do arquivo.

---

## Importando no Blender

1. *File → Import → Stanford (.ply)* e escolha o `modelo.ply`.
2. As cores estão nos **vértices**: no material, use um nó **Color Attribute** (ou *Attribute* "Col")
   ligado em *Base Color*; no modo de visualização *Solid*, escolha *Color → Attribute*.
3. **Unidades**: o arquivo está em **metros**. Em *Scene Properties → Units*, deixe *Metric* com
   *Unit Scale 1.0*. Se exportou com `--scale 1000` (mm), use *Unit Scale 0.001* ou reduza o objeto.
4. O `modelo.*` já vem com Y para cima. Se ficar deitado, gire 90° em X (no Blender, o importador de
   PLY/OBJ tem as opções *Forward/Up Axis*; use *Up: Y*).
5. O `zed_textured.obj` (preset ambiente) está no sistema da câmera: gire **180° em X** após importar.
6. Para impressão 3D: STL em metros fica 1000× pequeno em alguns fatiadores — exporte com `--scale 1000`.

No **MeshLab**, basta abrir o `.ply` (cores aparecem automaticamente). Úteis: *Filters → Cleaning and
Repairing* e *Filters → Remeshing → Screened Poisson*.

---

## Limitações encontradas neste PC

- **Hub USB 2.0 → só VGA**: com a câmera atrás de um hub USB 2.0, a resolução padrão HD720 falha
  (`CAMERA_FAILED_TO_SETUP`); só **VGA (672×376) a 15 fps** funciona. O ZedMesh tenta HD720 e cai para
  VGA automaticamente, mas VGA dá menos detalhe. **Ligue a câmera direto em uma porta USB 3 (azul,
  "SS") do PC** para usar HD720/HD1080 (`--resolution HD1080` para mais detalhe em objetos).
- **GPU Quadro P4000 (Pascal) → sem NEURAL**: os modos de profundidade por rede neural (NEURAL,
  NEURAL_LIGHT, NEURAL_PLUS) exigem GPU mais nova e retornam `NO_GPU_COMPATIBLE`. O ZedMesh usa
  **ULTRA** automaticamente (o aviso "ULTRA is deprecated" do SDK é inofensivo). QUALITY e PERFORMANCE
  também funcionam.
- O Open3D instalado é a versão **só CPU**: a fusão TSDF roda em uma thread separada para não travar a
  janela; se o PC não acompanhar, alguns quadros são descartados (aparece em "descartados") — é normal.
  Ao reprocessar um SVO (`--svo`) ou com `--headless`, nenhum quadro é descartado: a leitura espera a fusão.
- Os modos de rastreamento GEN_2/GEN_3 podem baixar um modelo (~33 MB) na primeira vez. O padrão é GEN_1.

---

## Solução de problemas

| Sintoma | Causa provável / solução |
|---------|--------------------------|
| `Nenhuma camera ZED encontrada` | cabo/porta; teste outra porta USB 3; feche outros programas que usam a câmera; veja no ZED Explorer |
| Só abre em VGA / `CAMERA_FAILED_TO_SETUP` | porta ou hub USB 2.0 — ligue direto em USB 3 |
| `NO_GPU_COMPATIBLE` com NEURAL | GPU Pascal: use `--depth-mode ULTRA` (o AUTO já faz isso) |
| "Rastreamento perdido" toda hora | pouca textura/luz, movimento rápido; use jornal embaixo do objeto, ande mais devagar |
| Modelo com buracos | ângulos não vistos, superfícies brilhantes/pretas; faça mais uma volta ou use `process --poisson` |
| Modelo "duplicado"/fantasma | o rastreamento escorregou; aperte **R** e recomece com movimentos mais lentos |
| Muitos "descartados" | normal em PC lento; ande mais devagar ou aumente `--voxel` |
| Objeto sem o tom verde na imagem | fora da faixa de profundidade (perto ou longe demais); aproxime/afaste ou ajuste `--min-depth`/`--max-depth` |
| Pedaços soltos no modelo | `process --keep-largest` |
| Mesa junto com o objeto | `process --remove-plane` |
| Modelo minúsculo/gigante no fatiador | unidades: use `--scale 1000` (mm) |
| Janela 3D não abre | driver OpenGL/área remota; use `--no-3d` (o scan funciona igual) |
| Erro inesperado | rode com `--debug` para ver o traceback, ex.: `python -m zedmesh scan --debug` |

---

## Estrutura do projeto

```
zedmesh/        código (camera, tsdf, spatial, postprocess, hud, live3d, scanner, cli)
tests/          testes (python -m unittest discover -s tests)
docs/DESIGN.md  contrato técnico dos módulos
scans/          saída dos scans (ignorada pelo git)
```
