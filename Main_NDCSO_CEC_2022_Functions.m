% NDCSO example for one CEC2022 benchmark function.
% In MATLAB, set the current folder to the directory containing this script.
populationSize = 50;
maxIterations = 500;
dim = 10;
lb = -100;
ub = 100;
functionID = 1;

if exist('cec22_test_func', 'file') ~= 3
    error('NDCSO:CECMex', 'A compiled cec22_test_func MEX file for this MATLAB platform is required.');
end
matrixFile = fullfile('input_data', sprintf('M_%d_D%d.txt', functionID, dim));
if ~isfile(matrixFile)
    error('NDCSO:CECData', 'Open the package folder in MATLAB. The benchmark needs %s.', matrixFile);
end

fobj = @(x) cec22_test_func(x(:), functionID);
[bestScore, bestPosition, convergenceCurve, info] = NDCSO(populationSize, maxIterations, lb, ub, dim, fobj);
fprintf('NDCSO on CEC2022 F%d (D=%d): %.16g after %d evaluations\n', functionID, dim, bestScore, info.Evaluations);
