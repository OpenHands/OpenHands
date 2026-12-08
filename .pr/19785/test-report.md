# Relatório de testes — PR #19787

`feat(llm): show the maximum upload size per provider in the LLM settings tab and apply it to attachment validation`

- Repositório: `dias-joao/OpenHands`, branch `feature/19785-per-provider-upload-limits`
- Base: `OpenHands:main`
- HEAD testado: `7f896b0` + as correções deste turno (não commitadas ainda)
- Data: 2026-12-08

---

## 1. Casos de uso desenhados

O PR toca um único invariante: **o mesmo arquivo tem que ser aceito ou rejeitado do mesmo jeito, independente do caminho**, e nenhuma mensagem pode prometer um limite que o sistema não aplica.
Os casos abaixo derivam desse invariante. `P` = provider, `L(P)` = limite documentado do provider, `E` = orçamento de embed derivado do frame.

### UC-1 — Selecionar provider e ver o limite correto na tela de LLM
| Cenário | Entrada | Esperado |
|---|---|---|
| UC-1.1 | anthropic selecionado | nota diz "5MB" |
| UC-1.2 | gemini selecionado | nota diz "20MB" |
| UC-1.3 | azure selecionado | nota diz "20MB" |
| UC-1.4 | vertex_ai selecionado | nota diz "7MB" |
| UC-1.5 | openai selecionado | nota diz **fallback**, não um número inventado |
| UC-1.6 | provider desconhecido | nota diz fallback |
| UC-1.7 | seleção limpa (`clear()`) | nota some, não fica com o provider anterior |
| UC-1.8 | deployment sobrescreve `anthropic: 10` | nota diz 10MB |
| UC-1.9 | override malformado (`"{not json"`, `-5`, `"10"`) | ignora e volta ao documentado |

### UC-2 — Anexar imagem no composer
| Cenário | Entrada | Esperado |
|---|---|---|
| UC-2.1 | imagem = L(P) exato | aceita |
| UC-2.2 | imagem = L(P) + 1 byte | rejeita, mensagem nomeia P e o limite |
| UC-2.3 | imagem ≤ L(P) mas > E | rejeita pelo limite de transporte, não pelo do provider |
| UC-2.4 | duas imagens, cada uma < L(P), soma > E | rejeita reportando o total |
| UC-2.5 | duas imagens cuja soma ≤ E | aceita |
| UC-2.6 | imagem exatamente em 3 MiB (constante antiga) | rejeita — é a regressão que o PR corrige |

### UC-3 — Enviar da home (launcher) e de tarefa pendente
| Cenário | Entrada | Esperado |
|---|---|---|
| UC-3.1 | launcher, imagem 4MB, anthropic | aceita (5MB) |
| UC-3.2 | mesmo arquivo, openai | rejeita com 3MB |
| UC-3.3 | flush de tarefa pendente | provider da fila chega ao envio |
| UC-3.4 | fila sem provider | cai no fallback explícito (`null`) |
| UC-3.5 | só `model: "openai/gpt-4o"` | provider derivado do prefixo |

### UC-4 — Arquivos que não são imagem
| Cenário | Entrada | Esperado |
|---|---|---|
| UC-4.1 | PDF 6MB em qualquer P | rejeita (limite de anexo 3MB, não o de imagem) |
| UC-4.2 | PDF 3MB em qualquer P | aceita |
| UC-4.3 | PDF 200B + imagem 4MB, anthropic | aceita (agregado usa o maior limite) |

### UC-5 — Resolução de provider a partir do model id
| Cenário | Entrada | Esperado |
|---|---|---|
| UC-5.1 | `anthropic/claude-...` | anthropic |
| UC-5.2 | `gpt-4o` (bare) | `null`, **não adivinha** |
| UC-5.3 | `/gpt-4o`, `""`, `null` | `null` |

---

## 2. Limites de LLMs de mercado (verificados nas docs oficiais)

Todos conferidos ao vivo na documentação do fabricante, não de memória:

| Provider | Limite publicado | Fonte |
|---|---|---|
| Anthropic (Claude API) | **10 MB** base64 | docs.claude.com — *vision* |
| Anthropic via Amazon Bedrock | **5 MB** base64 | docs.claude.com — *vision* (mesma página) |
| Google Gemini (API) | **20 MB** total de request inline | ai.google.dev — *image understanding* |
| Vertex AI | **7 MiB** inline | cloud.google.com/vertex-ai — *image understanding* |
| Azure OpenAI (gpt-with-vision) | **20 MB** por imagem | learn.microsoft.com — *gpt-with-vision* |
| OpenAI | **nenhum limite por imagem** (só 512MB de payload total) | — |

**Decisão do PR, validada:** anthropic usa **5 MB**, o piso entre a API (10 MB) e Bedrock (5 MB) — um deployment apontado para Bedrock rejeitaria 10 MB. O OpenAI fica no fallback de 3 MB em vez de receber um número inventado, e a UI diz que é fallback.

**Limite de transporte (não é do provider):** o agent server derruba a conexão para frames acima de `MAX_FRAME_BYTES = 4 MiB`. Base64 infla 4/3, então o teto de imagem embutida é `(4MiB − 64KiB) × 3/4 ≈ 2.95 MB`.

---

## 3. Correções feitas neste turno

O teste de cenários e a releitura do código acharam três problemas reais que os testes existentes não pegavam:

### 3.1 O número mostrado não era o número aplicado
`MAX_EMBEDDED_IMAGE_BYTES` era `Math.floor(3_096_576)` = **3 040 870 bytes**, mas a mensagem de erro imprimia o valor em MB cru:
```
Files exceeding 2.8999996185302734MB are not allowed for anthropic
```
Nenhum teste checava essa string em contexto de embed — a suíte passava verde com o número quebrado na cara do usuário.
**Fix:** o orçamento agora é arredondado *para baixo* no décimo de MB que a mensagem exibe, e um `formatMegabytes()` centraliza a formatação. O valor exibido passou a ser o valor aplicado (verificado por teste).

### 3.2 Nenhum teste provava que o provider chegava aos caminhos de envio
O comentário do PR afirma que `home-chat-launcher.tsx` e `flush-pending-task-attachments.ts` passam o provider. A suíte de `send-message-with-attachments` **mocka `file-validation`**, então só prova que o validador foi *chamado* — nunca que o provider chegou. Um `provider: null` fixo passaria em todos os testes.
**Fix:** nova suíte de integração mantendo a validação real; provada não-vacuosa (§4.3).

### 3.3 Comportamento de UX documentado (não corrigido, reportado)
O agregado compara o **total** da seleção com o **maior** limite por arquivo. Logo uma imagem de 5 MB (válida sozinha em anthropic) + um `.txt` de 200 bytes = rejeitada. Não é regressão (é o comportamento que o revisor pediu em `b2fb5bd`), mas é surpreendente. Ficou pinado como teste `KNOWN UX` para que a decisão seja visível em vez de descoberta por um usuário. Ver §6.

---

## 4. Evidência de execução

### 4.1 Suítes afetadas + novas
```
__tests__/utils/provider-upload-limits.test.ts
__tests__/utils/provider-upload-limits-audit.test.ts
__tests__/utils/provider-upload-limits-enforcement.test.ts
__tests__/utils/provider-upload-limits-scenarios.test.ts        (nova, 59 cenários)
__tests__/utils/send-message-attachment-limits.test.ts          (nova, 8)
__tests__/utils/provider-upload-limit-propagation.test.ts       (nova, 7)
__tests__/utils/attachment-size-validation.test.ts
__tests__/utils/send-message-with-attachments.test.ts
__tests__/components/chat/chat-interface.test.tsx
```
Resultado: **todos passando** (ver §4.4 para o agregado completo).

### 4.2 Correção de expectativas erradas (minhas, não do produto)
Três asserções da suíte nova falharam na primeira execução. Duas eram erro meu de modelagem e **uma revelou o comportamento 3.3**:

| Falha inicial | Diagnóstico | Ação |
|---|---|---|
| `displayedMb * MB ≤ embedLimit` | `2.9 * 1048576` = 3 040 870.4 > 3 040 870 | comparação ajustada para bytes inteiros |
| mesmo teste no caminho embed | idem arredondamento de float | `Math.floor(displayedMb * MB)` |
| "smaller file não puxa o agregado" | **produto rejeita**, como descrito em 3.3 | reescrito como `KNOWN UX` + caso válido separado |

### 4.3 Prova de que os testes novos não são vazios
Duas mutações deliberadas, cada uma revertida em seguida:

**(a) Voltar a constante plana de 3 MiB**
```
× leaves headroom in the frame for one image at the cap
× has room for the JSON envelope that carries the image
× rejects an image the send path would turn into an oversized frame
× stays inside the frame after base64 expansion and the data-URL prefix
× rejects a 3 MiB raw image that would encode past the 4 MiB frame
Tests  5 failed | 79 passed
```

**(b) Fixar `resolvedProvider = null` (simula provider não propagado)**
```
× accepts the same 4MB image when it is uploaded … provider allows it
× rejects that same 4MB upload under a provider whose limit is below it
× derives the provider from the model id when the caller passes only a model
× prefers an explicit provider over the model id
Tests  4 failed | 4 passed
```

### 4.4 Suíte completa, typecheck e lint
```
$ npx vitest run
 Test Files  1 failed | 916 passed (917)
      Tests  1 failed | 10873 passed | 1 skipped | 7 todo (10882)

$ npx tsc --noEmit
TSC_EXIT=0

$ npm run lint            # typecheck + eslint src + prettier --check
All matched files use Prettier code style!
LINT_EXIT=0
```

A única falha é **pré-existente e não relacionada**:

```
FAIL __tests__/scripts/docker-entrypoint-preflight.test.ts
  > rejects an existing inaccessible automation database before startup
AssertionError: expected +0 to be 1
```

Esse teste depende de `chmod` produzir um arquivo realmente inacessível, o que não acontece rodando como root. Verificado por `git stash -u` + execução em árvore limpa: **falha igual sem nenhuma alteração minha** (`Tests 1 failed | 12 passed`). O CI do PR já roda esse arquivo em container onde o teste passa.

---

## Screenshots

| # | Arquivo | O que mostra |
|---|---|---|
| 1 | `llm-settings-provider-limit.png` | Anthropic com override `{"anthropic":10}`: nota lê **10MB** para imagens e **3MB** para outros anexos |
| 2 | `llm-settings-openai-fallback-3mb.png` | `openai/gpt-4o` selecionado: nota cai no **fallback de 3MB** em vez de inventar um limite do provider |

O screenshot 2 é a evidência do UC-1.5: OpenAI não publica limite por imagem, e a UI diz isso em vez de mostrar um número que pareça documentado.

Screenshots adicionais da sessão em
`~/.openhands/agent-canvas/conversations/8f25954ba91a40ea9fa56a90c35ed3d1/observations/`.

---

## 6. Riscos residuais e recomendações

1. **Agregado vs. imagem no limite (3.3).** Imagem em `L(P)` + qualquer arquivo extra é rejeitada. Opções: (a) aplicar o limite de transporte só ao embed e deixar o upload HTTP sem agregado; (b) comparar o agregado de imagens com `L(P)` e o de não-imagens com 3 MB separadamente. Mexe na semântica aprovada pelo revisor, então **não alterei sem confirmação**.
2. **`MAX_FRAME_BYTES` duplicado no cliente.** O valor 4 MiB é espelhado de `openhands.agent_server.session_protocol`. Há um teste que pinça a igualdade, mas ele não lê o Python — se o servidor mudar, o teste não falha. Recomendo gerar essa constante no build.
3. **`providerForModelId` depende do prefixo.** Modelos bare salvos antes desta mudança caem no fallback de 3 MB. Migração de settings não foi implementada (fora do escopo do PR).
