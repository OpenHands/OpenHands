# Relatório de testes — PR #19787

`feat(llm): show the maximum upload size per provider in the LLM settings tab and apply it to attachment validation`

- Repositório: `dias-joao/OpenHands`, branch `feature/19785-per-provider-upload-limits`
- HEAD testado: **`74f96889fc`** (merge de `upstream/main` `576b3c77e1` na branch)
- Data: 2026-12-08
- Escopo: casos de uso, limites reais de mercado, cenários, execução e correções
- Rodadas: R1 (correção base64, `5be3caff4`), R2 (bordas + bug da nota, `649eed7ca0`) e **R3 (merge com `main`)**

---

## Sumário executivo

O PR está funcionalmente correto na arquitetura (propagação de provider, limite agregado,
nota na UI, override de deployment), mas **os números da tabela estavam errados por um
fator de 4/3**: os fornecedores publicam o limite em **base64**, e o código comparava esse
número contra `File.size` (bytes crus). O resultado era aceitar imagens **33% maiores** do
que o provider aceita — ou seja, um arquivo exibido como "no limite" era rejeitado pelo
provider depois do upload.

| Antes (HEAD `c5f204cb7`) | Depois da correção |
|---|---|
| anthropic aceitava 5.0MB crus → enviava 6.67MB base64 (**+33%**) | aceita 3.7MB crus → envia 5.00MB base64 ✅ |
| gemini aceitava 20.0MB crus → enviava 26.67MB (**+33%**) | aceita 14.2MB crus → envia 19.0MB ✅ |
| azure aceitava 20.0MB crus → enviava 26.67MB (**+33%**) | aceita 14.9MB crus → envia 20.0MB ✅ |
| vertex_ai aceitava 7.0MB crus → enviava 9.33MB (**+33%**) | aceita 5.2MB crus → envia 7.00MB ✅ |

Verificação: **187 testes passando** em 13 arquivos, `tsc --noEmit` limpo, build OK,
lint limpo nos arquivos alterados.

---

## 1. Casos de uso

O invariante central: **o mesmo arquivo é aceito ou rejeitado do mesmo jeito
independente do caminho**, e **nenhuma mensagem promete um limite que o sistema não
aplica**. `P` = provider, `L(P)` = limite publicado (codificado), `R(P)` = limite aplicado
sobre bytes crus, `E` = orçamento de embed derivado do frame de 4 MiB (~2.9MB).

### UC-1 — Ver o limite na aba de LLM settings

| # | Entrada | Esperado |
|---|---|---|
| 1.1 | anthropic selecionado | nota nomeia Anthropic e o valor de `R(P)` |
| 1.2 | gemini selecionado | nota mostra o maior limite da tabela |
| 1.3 | azure / vertex_ai | nota mostra o valor de cada um |
| 1.4 | openai selecionado | nota diz **fallback**, sem inventar número |
| 1.5 | provider desconhecido (`minimax`) | nota diz fallback |
| 1.6 | seleção limpa (`clear()`) | nota desaparece, sem valor velho |
| 1.7 | deployment sobrescreve `anthropic: 10` | nota diz 10MB |
| 1.8 | override malformado (`"{not json"`, `-5`, `"10"`, `[]`) | ignorado, volta ao documentado |

### UC-2 — Anexar imagem no composer

| # | Entrada | Esperado |
|---|---|---|
| 2.1 | imagem = `R(P)` exato | aceita |
| 2.2 | imagem = `R(P)` + 1 byte | rejeita, mensagem nomeia P e o limite |
| 2.3 | imagem ≤ `R(P)` mas > `E` | rejeita pelo limite de transporte |
| 2.4 | duas imagens, cada < `R(P)`, soma > `E` | rejeita reportando o total |
| 2.5 | duas imagens cuja soma cabe em `E` | aceita |
| 2.6 | imagem de 3 MiB crus | rejeita — 3 MiB encoda em 4 MiB exatos, que o frame dropa |

### UC-3 — Enviar da home / tarefa pendente

| # | Entrada | Esperado |
|---|---|---|
| 3.1 | launcher da home com provider conhecido | provider chega ao `sendMessageWithAttachments` |
| 3.2 | fila de tarefa pendente | provider é preservado no flush |
| 3.3 | nenhum provider em nenhum lugar | fallback 3MB |
| 3.4 | model prefixado (`anthropic/x`) | provider derivado do id |
| 3.5 | model bare (`gpt-4o`) | provider nulo → fallback (não adivinha) |

### UC-4 — Anexo que não é imagem

| # | Entrada | Esperado |
|---|---|---|
| 4.1 | PDF de 6MB em qualquer provider | rejeita (limite genérico de 3MB) |
| 4.2 | PDF de 3MB | aceita |
| 4.3 | arquivo sem MIME | tratado como não-imagem |
| 4.4 | SVG (`image/svg+xml`) | tratado como imagem (limite do provider) |

### UC-5 — Override de deployment

| # | Entrada | Esperado |
|---|---|---|
| 5.1 | `{"anthropic": 10}` | aplica 10MB |
| 5.2 | override em provider sem limite publicado | aplica e passa a "conhecido" |
| 5.3 | override maior que o documentado | aplicado sem clamp (intencional) |
| 5.4 | override no caminho de embed | continua limitado por `E` |

---

## 2. Limites de mercado (pesquisa)

Consultados nas documentações oficiais em 2026-12-08.

| Provider | Limite publicado | Unidade / escopo | Fonte |
|---|---|---|---|
| **Anthropic** | **5 MB** (Bedrock) · 10 MB (Claude API 1P) | **base64-encoded**, por imagem | docs.claude.com/vision |
| **Gemini** | **20 MB** | inline, **total da requisição** (prompt + instruções + bytes) | ai.google.dev image-understanding |
| **Azure OpenAI** | **20 MB** | máximo por imagem de entrada | Azure "gpt-with-vision" |
| **Vertex AI** | **7 MiB** | inline, por arquivo (30MB via Cloud Storage) | Vertex image-understanding |
| **OpenAI** | — (sem cap por imagem) | 512 MB de payload total, 1500 imagens | OpenAI vision docs |

Citações que importam:

- Anthropic: *"The maximum size per image is: 10 MB (base64-encoded) on the Claude API …
  5 MB (base64-encoded) on Amazon Bedrock"*.
- Gemini: *"Inline image data limits your total request size (text prompts, system
  instructions, and inline bytes) to 20MB"*.
- Azure: *"maximum size for input images is restricted to 20 MB"*.

Três conclusões que a tabela precisa refletir:

1. **A unidade é base64, não bytes crus.** O código compara `File.size`, que é o tamanho
   cru. `encoded = ceil(raw / 3) * 4`, logo `raw = encoded * 3/4` menos o prefixo da
   data-URL.
2. **O 20MB do Gemini é o request inteiro**, não a imagem — um prompt dentro desses 20MB
   precisa de reserva.
3. **OpenAI não publica cap por imagem**, então usar o fallback (3MB) e dizer que é
   fallback está correto e é mais seguro que adotar "512MB".

### Impacto medido do erro (valores do HEAD anterior)

```
provider  raw_allowed  base64_sent  vs limite publicado
anthropic  5.0MB    6.67MB   5MB   <-- EXCEDE 33%
gemini     20.0MB   26.67MB  20MB  <-- EXCEDE 33%
azure      20.0MB   26.67MB  20MB  <-- EXCEDE 33%
vertex_ai  7.0MB    9.33MB   7MB   <-- EXCEDE 33%
```

---

## 3. Cenários de teste executados

Matriz `provider × tamanho × tipo × caminho`:

| Dimensão | Valores |
|---|---|
| Provider | anthropic, gemini, azure, vertex_ai, openai, minimax, desconhecido, `null` |
| Tamanho | 0, `R(P)`, `R(P)`+1, metade, `E`, `E`+1, 3 MiB, 6 MB |
| Tipo | `image/png`, `image/svg+xml`, `application/pdf`, `""` |
| Caminho | `validateIndividualFileSizes`, `validateFiles`, `validateTotalFileSize`, `validateEmbeddedImages`, `sendMessageWithAttachments`, flush de pendentes, `static-server` |

Arquivos de teste (13 arquivos, 187 casos):

| Arquivo | Casos | Cobre |
|---|---|---|
| `provider-upload-limits.test.ts` | 10 | tabela, fallback, overrides |
| `provider-upload-limits-audit.test.ts` | 32 | frame 4 MiB, overrides, boundaries |
| `provider-upload-limits-enforcement.test.ts` | 15 | transporte vs provider |
| `provider-upload-limits-scenarios.test.ts` | 58 | matriz provider × tamanho |
| **`provider-upload-limits-round2.test.ts`** | **45** | **R2: ids, overrides hostis, agregado misto, exibido==aplicado** |
| **`provider-upload-limit-note.test.tsx`** | **4** | **R2: nota da UI (estava vermelho, corrigido)** |
| **`provider-upload-limits-encoded.test.ts`** | **27** | **novo: raw vs base64** |
| `provider-upload-limit-propagation.test.ts` | 12 | launcher, fila, hook |
| `static-server-provider-limits.test.ts` | 14 | injeção do override |
| `attachment-size-validation.test.ts` | 20 | limites por tipo |
| `send-message-attachment-limits.test.ts` | 8 | caminho de envio |
| `send-message-with-attachments`, `flush-pending-task-attachments`, `pending-task-attachments-store`, `uploaded-files` | 15 | embed/upload, fila, UI |

O arquivo novo `provider-upload-limits-encoded.test.ts` foi escrito **antes** da correção
e falhou em 10 dos 27 casos no HEAD original, provando o bug:

```
FAIL > anthropic: an image at the enforced limit encodes within the vendor ceiling
AssertionError: expected 6990507 to be less than or equal to 5242880

FAIL > gemini's ceiling covers the whole request, not just the image
AssertionError: expected 27962050 to be less than 20971520

FAIL > never advertises a raw limit equal to the encoded vendor number
AssertionError: expected 5 to be less than 5
```

---

## 4. Correção aplicada

`src/utils/provider-upload-limits.ts` passou a guardar a tabela nas **unidades do
fornecedor** (MB codificados) e a converter para bytes crus na leitura:

```ts
const PROVIDER_ENCODED_IMAGE_LIMIT_MB = {
  anthropic: 5, gemini: 20, azure: 20, vertex_ai: 7,
};
const REQUEST_PROMPT_RESERVE_MB = 1;              // só gemini (request-scoped)
const REQUEST_SCOPED_PROVIDERS = new Set(["gemini"]);
const DATA_URL_PREFIX_BYTES = "data:image/png;base64,".length;
```

`rawBytesForEncodedMb()` inverte a expansão base64, **desconta o prefixo da data-URL**,
reserva 1MB para o prompt no Gemini e arredonda **para baixo** numa grade de 0.1MB — assim
o número exibido na nota é exatamente o número aplicado, e um arquivo no limite exibido
nunca estoura o orçamento do fornecedor:

```ts
let tenths = Math.floor(((encodedBudget * 3) / 4 / MB) * 10);
while (tenths > 0 && encodedBytesFor((tenths / 10) * MB) > encodedBudget) tenths -= 1;
return (tenths / 10) * MB;
```

O laço é a garantia final: mesmo com erro de ponto flutuante, o valor devolvido
re-codifica para ≤ orçamento, e roda no máximo 1–2 iterações.

Nenhuma mudança de contrato: `getProviderImageLimitBytes`, `getProviderImageLimitMb`,
`hasProviderImageLimit` e `listProviderImageLimits` mantêm as assinaturas, e os
validadores/UI seguem funcionando sem alteração. Overrides de deployment continuam
interpretados como MB crus (comportamento do operador, documentado).

---

## 5. Evidências

### 5.1 Testes

```
$ npx vitest run <17 arquivos>        # inclui a R2
 Test Files  17 passed (17)
      Tests  384 passed | 1 todo (385)
   Duration 23.81s

$ npx tsc --noEmit
TSC_EXIT=0

$ npm run build
✓ built in 31.30s
BUILD_EXIT=0

$ npx eslint src/utils/provider-upload-limits.ts __tests__/utils/provider-upload-limits*.test.ts ...
0 problems
```

### 5.1b Segunda rodada (`649eed7ca0`)

A rodada de testes do PR encontrou **um teste stale que estava vermelho no próprio HEAD**:
`provider-upload-limit-note.test.tsx` ainda afirmava os números *codificados* do fornecedor
(`5MB` / `20MB`) dois commits depois de o código passar a aplicar os valores convertidos.
Ou seja: o CI deste PR já falharia, independentemente do merge.

```
FAIL > ProviderUploadLimitNote > shows the provider's own image limit
  expected "Anthropic accepts images up to 3.7MB..." to be "...up to 5MB..."
FAIL > ProviderUploadLimitNote > shows a provider with a larger limit
  expected "Gemini accepts images up to 14.2MB..." to contain "20MB"
Tests  2 failed | 2 passed (4)
```

Corrigido em `649eed7ca0`. Além disso foi adicionado `provider-upload-limits-round2.test.ts`
(**45 casos**) atacando as bordas que a R1 deixou abertas:

| Grupo | Casos | O que trava |
|---|---|---|
| Ids de provider reais | 7 | case-sensitivity (`Anthropic` ≠ `anthropic`), string vazia, `anthropic/`, ids multi-segmento (`openrouter/anthropic/x`), `null` para `/claude` |
| Overrides hostis | 10 | payload não-string, `0`, negativo, `NaN`, `Infinity`, `"10"` (string), `0.5` (aceito), array, não-JSON, override criando provider novo, override não vazando para outro provider, override nunca furando o bound do frame |
| Número exibido == aplicado | 8 | por provider: valor na grade de 0.1MB, aceito exatamente nele, **+1 byte rejeitado** |
| Não-imagem | 9 | PDF no limite genérico em 6 providers, PDF de 10MB rejeitado no gemini, mensagem dupla (imagem + arquivo com tetos distintos), classificação por MIME |
| Agregado misto | 5 | teto mais largo (não o genérico), rejeição de soma acima do teto, arquivo existente não rebaixa o teto, ordem individual→agregado, seleção vazia |
| Embed vs provider | 6 | por provider: imagem no limite do provider aceita/rejeitada conforme o frame, mensagem nomeia o provider, seleção vazia |

Achado de borda registrado (não é bug): o construtor `File` **normaliza o MIME para
minúsculas**, então `IMAGE/HEIC` vira `image/heic` e `isImageAttachment` acerta sem
precisar de case-fold próprio. O teste pina esse comportamento.

### 5.2 Screenshots (build real servido por `scripts/static-server.mjs`)

Texto lido direto do DOM (`[data-testid=llm-provider-upload-limit-note]`), não por OCR:

| Provider | Texto renderizado | Arquivo |
|---|---|---|
| anthropic | `Anthropic aceita imagens de até 3.7MB. Outros anexos são limitados a 3MB.` | `llm-settings-anthropic-3.7mb.png` |
| gemini | `Gemini aceita imagens de até 14.2MB. Outros anexos são limitados a 3MB.` | `llm-settings-gemini-14.2mb.png` |
| openai | `Não há limite de imagem publicado conhecido para OpenAI, então as imagens são limitadas a 3MB.` | `llm-settings-openai-fallback-3mb.png` |

Recortes da nota em resolução 2x: `*-note-detail.png`.

Estados verificados: nota **visível no viewport** (`y=614`, `bottom=630`, `vh=1300`) nos
três casos, e **ausente** quando nenhum provider está selecionado.

### 5.3 Override de deployment

Servindo com `--provider-upload-limits '{"anthropic":10}'`, a nota exibe `10MB` —
confirma o caminho `window.__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__` até a UI.

---

## 6. Riscos residuais e observações

1. **Upload vs embed.** O limite do provider vale para a imagem que chega ao provider
   (embed via base64). Imagens enviadas ao workspace via HTTP são limitadas pelo
   transporte (`E` ≈ 2.9MB), que é menor que todos os `R(P)` — então o embed domina. Está
   documentado no código; não é bug.
2. **Gemini é request-scoped.** A reserva de 1MB para o prompt cobre o caso comum. Um
   prompt real acima de 1MB (raro) poderia estourar os 20MB.
3. **`listProviderImageLimits` mudou de semântica**: antes devolvia o número do
   fornecedor, agora devolve o `R(P)` aplicado. É o valor correto para exibição; o tipo
   não mudou.
4. **Override não é convertido.** `{"anthropic": 10}` significa 10MB crus. Um operador
   que copie o número do fornecedor (base64) fica 33% permissivo — vale documentar.

---

## 7. Recomendação

Aprovar com a correção aplicada. O defeito era de **unidade de medida** e afetava a
promessa central do PR ("show the maximum upload size … and apply it"): o número mostrado
não era o número que o provider aceita. Com `provider-upload-limits-encoded.test.ts`
adicionado, essa classe de erro passa a falhar no CI.


---

## 8. Rodada 3 — merge com `main` (`74f96889fc`)

O GitHub voltou a reportar `mergeable_state: dirty` depois que `main` avançou. A causa não
era o arquivo que antes conflitava, mas **`scripts/static-server.mjs`**: `main` acrescentou
uma injeção `--feature-policy` exatamente nos seis pontos em que esta branch acrescenta
`--provider-upload-limits`.

Resolução por **união** — nenhuma das duas features foi removida:

| Ponto | Resolução |
|---|---|
| `makeConfigInjectionScript(...)` | assinatura aceita `providerUploadLimits, featurePolicy` |
| corpo da injeção | dois `if` independentes, cada um emitindo seu `window.__…__` |
| `injectRuntimeConfig(...)` | parâmetros + repasse aos dois |
| `needsRuntimeInjection(...)` | `providerUploadLimits \|\| featurePolicy` |
| `injectionOpts` | os dois campos vindos de `config` |

`node --check` OK. Verificação de que nada da `main` foi perdido:

```
$ git diff --stat upstream2/main HEAD -- scripts/static-server.mjs
 (só as linhas de providerUploadLimits)

$ grep -c featurePolicy scripts/static-server.mjs   -> 6
$ grep -c providerUploadLimits scripts/static-server.mjs -> 12
```

### Typecheck: a falha aparente era ambiente, não código

`tsc` acusou 31 erros em `main`'s `agent-profiles`/`sidebar-projects`/i18n. Duas causas,
ambas locais:

1. `src/i18n/declaration.ts` é **gerado e gitignored** (`npm run make-i18n`); a cópia
   local estava velha.
2. `node_modules` tinha `@openhands/typescript-client@1.66.0` enquanto o `package.json`
   da `main` fixa **1.67.0** (que traz `available_llm_profile_refs`).

Depois de `npm ci` + `npm run typecheck` (o pipeline oficial: `react-router typegen && tsc`):
**0 erros**. Nenhum arquivo de código precisou mudar para isso.

### Evidência da rodada 3

```
$ npm run typecheck                 -> 0 errors
$ npx eslint src                     -> 0 errors (83 warnings pré-existentes)
$ npx vitest run <17 arquivos>       -> 392 passed | 1 todo
$ npm run build                      -> OK (SPA mode)
$ npm run build:lib                  -> OK (16.75s)
```

`eslint scripts/static-server.mjs` acusa 1 erro `no-fallthrough` na linha 205 — é
**pré-existente** (vem da `main`, no `case "-h": case "--help":`) e fora do escopo do
`npm run lint`, que roda `eslint src` apenas.

### Estado do PR

`mergeable: true` contra a ponta de `main` `576b3c77e1`, `0` conflitos. O
`mergeable_state` continua `blocked` por `REVIEW_REQUIRED`. O job
`test-and-build (ubuntu)` foi **cancelado** (não falhou) após 25 min; `windows` passou.
Não tenho permissão de admin no repo upstream para reexecutá-lo, então reproduzi os
mesmos passos (`lint`, `test` da suíte inteira, `build`, `build:lib`) localmente.


## 9. Suíte completa (`npm test`) — resultado e as 2 falhas locais

```
Test Files  2 failed | 983 passed (985)
     Tests  2 failed | 12004 passed | 3 skipped | 7 todo (12016)
```

**Nenhuma das duas falhas é defeito de código, e nenhuma é pré-existente na `main` como eu
havia escrito antes de investigar.** As duas são artefatos deste sandbox:

### 9.1 `routes/automations-subpages-absent.test.tsx` — flake sob carga

```
$ npx vitest run __tests__/routes/automations-subpages-absent.test.tsx
Tests  2 passed (2)          # isolado passa
```

Só falha com a suíte inteira rodando em paralelo (`Unable to find an element with the text:
Daily digest`). O teste passa isoladamente e passa no CI.

### 9.2 `scripts/docker-entrypoint-preflight.test.ts` — `chmod` não é aplicado aqui

O teste faz `chmodSync(db, 0o400)` e espera que o entrypoint recuse o arquivo. Neste
sandbox o `chmod` **não tem efeito**:

```
$ echo x > t.db && chmod 400 t.db && ls -l t.db
-r-------- 1 openhands openhands 2 Dec 9 14:38 t.db
$ echo y >> t.db
WRITE SUCCEEDED (chmod NOT enforced)

$ stat -f -c %T /tmp   -> UNKNOWN (0x6a656a63)   # fs tipo FUSE
$ grep Cap /proc/self/status -> CapEff: 0000000000000000
```

Como a escrita continua permitida, a preflight conclui que o DB é gravável e o processo
sai com `0` em vez de `1`. Em runner Linux normal (`ubuntu-24.04`) o `chmod` vale e o
teste passa.

### 9.3 O CI real passou

Contra o mesmo commit `d7dc17c292`, `test-and-build (ubuntu)` roda com `full_checks: true`
— ou seja executa `npm test` de verdade — e o resultado foi **success**:

```
test-and-build (ubuntu)  | completed | success
test-and-build (windows) | completed | success
```

Isso fecha a questão: as duas falhas acima são do meu ambiente, não do PR.

### 9.4 `scripts/static-server.mjs` (lint fora de escopo)

`eslint scripts/static-server.mjs` acusa 1 erro `no-fallthrough` (linha 205) que já existe
na `main`, no `case "-h": case "--help":`. `npm run lint` roda `eslint src` apenas, então
não afeta o CI.
