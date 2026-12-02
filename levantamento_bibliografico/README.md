# Levantamento estruturado da literatura
 
Protocolo, triagem e síntese do levantamento que fundamenta a revisão curta do artigo.
 
## Protocolo
 
- **Bases e data:** PubMed e IEEE Xplore, busca executada em 02/10/2026.
- **String:** `("Explainable AI" OR XAI OR SHAP OR LIME) AND (stability OR robustness OR perturbation OR fidelity OR consistency) AND (diabetes OR "type 2 diabetes" OR PIMA OR "Pima Indians")`, na caixa de busca padrão de cada base (All Fields no PubMed; All Metadata no IEEE Xplore).
- **Filtros:** PubMed: idioma inglês e período de 2023 a outubro de 2026; IEEE Xplore: idioma inglês. Campos e filtros foram documentados depois da execução.
- **Eixos:** Eixo A, estudos de XAI aplicados ao diabetes; Eixo B, estudos que avaliam propriedades das explicações, sem restrição de domínio.
- **Critérios de exclusão:** E1 duplicatas; E2 ausência de método de XAI pertinente; E3 diabetes fora do escopo (retinopatia, complicações, diabetes tipo 1, glicemia, farmacologia, epidemiologia ou gestão); E4 outro domínio sem avaliação das explicações; E5 falso positivo lexical (por exemplo, "LIME" ou "perturbation").
- **Triagem:** classificação por título e metadados com apoio de ferramentas de IA generativa, adotada pela autora; leitura em texto completo e inclusão na síntese sem delegação às ferramentas; sem segundo avaliador humano.
 
## Fluxo
 
| Etapa | n |
|---|---|
| PubMed: exibidos / exportados | 127 / 123 |
| IEEE Xplore: exportados | 89 |
| Duplicatas removidas | 3 |
| Registros únicos | 209 |
| Excluídos por título e metadados | 165 (E2 = 39; E3 = 46; E4 = 77; E5 = 3) |
| Reincorporados na verificação das exclusões E2 | 3 |
| Exclusões finais | 162 (E2 = 34; E3 = 48; E4 = 77; E5 = 3) |
| Retidos e lidos em texto completo | 47 |
| Estudos na síntese | 14 (Regra 1: 10; Regra 2: 3 reincorporados + 1 de busca exploratória) |
 
## Arquivos
 
- `Triagem_e_extracao.xlsx`: corpus unificado, triagem por título e metadados, leitura prioritária e matriz de extração. A aba "Segunda triagem" registra a classificação por título e metadados, anterior à verificação das exclusões E2, e a decisão após a leitura integral dos registros retidos nessa etapa (44 do corpus e os 2 estudos da busca exploratória). A aba "Log de alterações" registra as atualizações de 02/12/2026.
- `Correcao_segunda_triagem.xlsx`: verificação das 39 exclusões por E2 (com a decisão e o motivo de cada registro), contagens finais (162 excluídos; 47 retidos e lidos em texto completo; 14 estudos na síntese) e composição da síntese. As contagens finais, reportadas no artigo, estão nesta planilha.
 
