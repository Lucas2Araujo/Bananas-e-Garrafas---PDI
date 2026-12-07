Banana + Garrafa = bananarrafa


imagens - HSV (tons de cinza as vezes)
filtro gaussiano + gama (2.0)
otsu para segmentação (testes no dataset com limiarização adaptativa, watershed e graphcut)
Morfologia matemática - fechamento e em testes region filling (pra ajudar a tapar buraco)
extratores - LBP (local binary patterns) e Chain code (código da cadeia) ou seja, forma e textura
classificação - Random Forest

saída = (banana ou garrafa) %