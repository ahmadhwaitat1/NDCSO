% NDCSO example for one of the 23 classical benchmark functions.
populationSize = 50;
maxIterations = 500;
functionName = 'F1';
[lb, ub, dim, fobj] = NDCSO_Get_F(functionName);
[bestScore, bestPosition, convergenceCurve, info] = NDCSO(populationSize, maxIterations, lb, ub, dim, fobj);
fprintf('NDCSO on classical %s (D=%d): %.16g after %d evaluations\n', functionName, dim, bestScore, info.Evaluations);
