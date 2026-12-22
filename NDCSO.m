function [bestF, bestX, curve, info] = NDCSO(N, Max_iter, lb, ub, D, fobj, opts)
%NDCSO Adaptive Diatom Contact-Switching Optimizer (research prototype v1.0).
%   [bestF,bestX,curve,info] = NDCSO(N,Max_iter,lb,ub,D,fobj,opts)
%   Minimizes fobj(x) over lb <= x <= ub. The first 6 parameters match
%   the common GWO MATLAB interface, with an optional seventh opts struct.
%
%   Scientifically motivated behavior:
%     (1) One-raphe gliding: high-curvature differential pivoting.
%     (2) Two-raphe gliding: low-curvature stable differential translation.
%     (3) Detachment/re-adhesion: best-guided micro-glide or reset.
%   Operators (1)/(2) use a contact mechanics bank produced by
%   the local ndcso_contact_model function; successful search steps adapt future F and CR.
%   This is an engineering hybrid (not an experimentally fitted cell model).
%
%   Fairness: every call to fobj, including initialization, detachment,
%   restart, and refinement, uses exactly ONE counted objective evaluation.
%   There is no access to the true optimum, test labels, or gradient.
%
%   Options (see default_options at bottom):
%     MaxFEs: N*Max_iter          -- exact total evaluation budget
%     Seed: []                  -- set seed with caller RNG restored
%     InitialPopulation: []     -- supply feasible common N-by-D starts
%     ContactPolicy: 'adaptive' -- or 'fixed_one'/'fixed_two'/'random'
%     UseCurvature: true
%     UseRefinement: true       -- enables detachment / micro-glide
%     UseArchive: true
%     UsePopulationReduction: true
%     UseSuccessHistory: true
%     UseRestart: true
%     RecordEvery: N
%
%   Reference on the actual biological contact mechanism: Golfier et al.,
%   PNAS (2026), doi:10.1073/pnas.2506122123.
%   Differential self-adaptation and p-best motion are established
%   evolutionary-computation concepts; their use is NOT claimed as novel.

if nargin < 7 || isempty(opts), opts = struct(); end
validate_integer(N, 6, 'N');
validate_integer(Max_iter, 1, 'Max_iter');
validate_integer(D, 1, 'D');
if ~isa(fobj,'function_handle')
    error('NDCSO:Objective', 'The objective must be a function handle.');
end
lb=expand_bounds(lb,D,'lb');
ub=expand_bounds(ub,D,'ub');
span=ub-lb;
if any(span<0) || any(~isfinite(span))
    error('NDCSO:Bounds','Bounds must be finite and lb <= ub.');
end
active=(span>0); activeD=sum(active);
o=default_options(opts,N,Max_iter);
if ~isempty(o.Seed)
    rngPrevious=rng();
    cleanupRNG=onCleanup(@()rng(rngPrevious)); %#ok<NASGU>
    rng(o.Seed,'twister');
end

% Work in normalized coordinates, without evaluating anything here.
if isempty(o.InitialPopulation)
    X=rand(N,D); X(:,~active)=0;
else
    X0=double(o.InitialPopulation);
    if ~isnumeric(o.InitialPopulation) || ~isreal(o.InitialPopulation) || ...
        ~isequal(size(X0),[N,D]) || any(~isfinite(X0(:))) || ...
        any(any(bsxfun(@lt,X0,lb))) || any(any(bsxfun(@gt,X0,ub)))
        error('NDCSO:Init','InitialPopulation must be a feasible N-by-D real matrix.');
    end
    safeSpan=span; safeSpan(~active)=1;
    X=bsxfun(@rdivide,bsxfun(@minus,X0,lb),safeSpan);
    X(:,~active)=0;
end

B=o.MaxFEs;
BestHistory=Inf(1,B);
bestF=Inf; bestZ=X(1,:); bestX=lb+bestZ.*span;
fitness=Inf(N,1);
fes=0; invalidCount=0; lastBestFE=0;
for i=1:N
    if isempty(o.InitialPopulation)
        fitness(i)=evaluate(X(i,:));
    else
        fitness(i)=evaluate(X(i,:),double(o.InitialPopulation(i,:)));
    end
end

% Biophysical curvature: the same contact geometry for both modes.
% The speed attenuation below is an ENGINEERING controller, informed by
% the observed negative association of path curvature with cell speed.
bank=struct('Curvature',zeros(2,21),'RawSpeed',zeros(2,21));
for m=1:2
    for j=1:21
        c=ndcso_contact_model(m,(j-1)/20);
        bank.Curvature(m,j)=c.Curvature;
        bank.RawSpeed(m,j)=c.Speed;
    end
end

popN=N;
archive=zeros(0,D);
stall=zeros(N,1);
H=o.HistorySize;
MF=o.InitialF*ones(1,H);
MCR=o.InitialCR*ones(1,H);
memSlot=1;
modeScore=[0.50,0.50,0.50];
modeAttempts=zeros(1,3);
modeSuccesses=zeros(1,3);
modeEvaluations=zeros(1,3);
restartCount=0;
shrinkEvents=0;
lastModeProb=[1/3,1/3,1/3];
sweep=0;

while fes < B
    progress=fes/B;
    [~,order]=sort(fitness,'ascend');
    if o.UsePopulationReduction
        minN=max(6,ceil(0.20*N));
        targetN=max(minN,round(N-(N-minN)*progress^1.25));
        if popN>targetN
            keep=sort(order(1:targetN));
            X=X(keep,:);fitness=fitness(keep);stall=stall(keep);
            popN=targetN;
            shrinkEvents=shrinkEvents+1;
            [~,order]=sort(fitness,'ascend');
        end
    end

    sweep=sweep+1;
    orderSweep=randperm(popN);
    batchAttempts=zeros(1,3);
    batchSuccess=zeros(1,3);
    sf=zeros(1,popN);scr=zeros(1,popN);sw=zeros(1,popN);nSuccessful=0;

    for it=1:numel(orderSweep)
        if fes>=B, break; end
        i=orderSweep(it);
        fraction=fes/B;
        [~,order]=sort(fitness,'ascend');
        noGainSweeps=(fes-lastBestFE)/max(1,popN);
        stagnation=min(1,stall(i)/max(8,round(1.3*activeD)));
        diversity=mean(std(X(:,active),1,1));
        if isempty(diversity) || ~isfinite(diversity), diversity=0;end
        relative=modeScore/max(sum(modeScore),eps);

        % Contact switch policy responds to stagnation, diversity and
        % observed success; it does not depend on function identity.
        pivotProb=clip(0.28+0.18*stagnation + ...
            0.10*double(diversity<0.04) + ...
            0.22*(relative(1)-relative(2))-0.12*fraction,0.10,0.62);
        refineProb=clip(0.08+0.12*fraction + ...
            0.10*noGainSweeps/(noGainSweeps+8)+ ...
            0.18*(relative(3)-1/3),0.05,0.32);
        if ~o.UseRefinement, refineProb=0;end
        switch o.ContactPolicy
            case 'fixed_one', pivotProb=1-refineProb;
            case 'fixed_two', pivotProb=0;
            case 'random', pivotProb=(1-refineProb)/2;
        end
        if ~o.UseRefinement
            probabilities=[pivotProb,1-pivotProb,0];
        else
            probabilities=[pivotProb,1-pivotProb-refineProb,refineProb];
        end
        probabilities=max(0,probabilities);
        if strcmp(o.ContactPolicy,'adaptive')
            if o.UseRefinement
                probabilities=max(probabilities,[0.05,0.05,0.05]);
            else
                probabilities(1:2)=max(probabilities(1:2),0.05);
            end
        end
        probabilities=probabilities/sum(probabilities);
        lastModeProb=probabilities;
        r=rand();
        if r<probabilities(1), mode=1;
        elseif r<probabilities(1)+probabilities(2),mode=2;
        else,mode=3;
        end
        batchAttempts(mode)=batchAttempts(mode)+1;
        modeAttempts(mode)=modeAttempts(mode)+1;
        modeEvaluations(mode)=modeEvaluations(mode)+1;

        if o.UseSuccessHistory
            h=randi(H);
            F=MF(h)+o.FCauchyWidth*tan(pi*(rand()-0.5));
            if F<=0, F=0.15;end
            F=clip(F,0.08,1);
            CR=clip(MCR(h)+o.CRNormalWidth*randn(),0.03,1);
        else
            F=o.InitialF; CR=o.InitialCR;
        end

        if mode==3
            % Transition through detachment, followed by adhesion near
            % promising trajectories or a fresh region under stagnation.
            if o.UseRestart && noGainSweeps>12 && rand()<0.38
                restartCount=restartCount+1;
                if rand()<0.5
                    trial=rand(1,D);
                else
                    trial=bestZ+(0.02+0.4*diversity)*randn(1,D);
                end
            else
                eliteCount=max(3,ceil(0.22*popN));
                a=order(randi(min(eliteCount,popN)));
                pair=randperm(popN,2);
                direction=X(pair(1),:)-X(pair(2),:);
                radius=0.10*(1-fraction)^2+0.003;
                trial=bestZ+radius*randn(1,D)+ ...
                    0.25*F*(0.3+0.7*(1-fraction))*direction;
                % Random draw a above only for equitable access to the
                % elite pool; blend weakly with the chosen elite.
                trial=0.96*trial+0.04*X(a,:);
            end
            trial=reflect_bounds(trial,active);
        else
            eliteCount=max(2,ceil(popN*(0.12+0.18*fraction)));
            eliteID=order(randi(eliteCount));
            pbest=X(eliteID,:);
            available=1:popN;available(i)=[];
            r1=available(randi(numel(available)));
            others=1:popN;others(others==i | others==r1)=[];
            if o.UseArchive && ~isempty(archive)
                pool=[X(others,:);archive];
            else
                pool=X(others,:);
            end
            r2=pool(randi(size(pool,1)),:);
            delta=F*(pbest-X(i,:))+F*(X(r1,:)-r2);
            delta(~active)=0;
            lateral=X(r1,:)-X(i,:);
            lateral(~active)=0;

            q=randi(size(bank.Curvature,2));
            kappa=bank.Curvature(mode,q);
            if o.UseCurvature && activeD>=2
                theta=min(o.MaxTurnAngle, ...
                    o.TurnGain*abs(kappa)*min(1,norm(delta))* ...
                    (0.90+0.20*rand()));
                if rand()<0.5,theta=-theta;end  % reversible gliding
            else
                theta=0;
            end
            % Larger curvature encourages shorter, sharper movements.
            contactSpeed=1/(1+o.CurvatureDrag*abs(kappa));
            travel=contactSpeed*curved_step(delta,lateral,theta,active);
            trial=X(i,:);
            if mode==1, crossover=min(CR,0.72);else,crossover=CR;end
            mask=rand(1,D)<crossover;
            activeIDs=find(active);
            if ~isempty(activeIDs)
                forceCoordinate=activeIDs(randi(numel(activeIDs)));
                mask(forceCoordinate)=true;
            end
            mask(~active)=false;
            trial(mask)=X(i,mask)+travel(mask);
            if mode==1 && activeD>0 && rand()<0.10*(1-fraction)
                k=activeIDs(randi(activeD));
                burst=clip(tan(pi*(rand()-0.5)),-3,3);
                trial(k)=trial(k)+0.3*burst;
            end
            trial=reflect_bounds(trial,active);
        end

        oldFitness=fitness(i);
        fTrial=evaluate(trial);
        improvement=isfinite(fTrial) && fTrial<oldFitness;
        if improvement
            if isfinite(oldFitness)
                increment=max(1e-12,(oldFitness-fTrial)/max(1,abs(oldFitness)));
            else
                increment=1;
            end
            if o.UseArchive && mode<3
                archive=[archive;X(i,:)]; %#ok<AGROW>
                if size(archive,1)>2*N
                    archive(randi(size(archive,1)),:)=[];
                end
            end
            X(i,:)=trial;
            fitness(i)=fTrial;
            stall(i)=0;
            batchSuccess(mode)=batchSuccess(mode)+1;
            modeSuccesses(mode)=modeSuccesses(mode)+1;
            if mode<3
                nSuccessful=nSuccessful+1;
                sf(nSuccessful)=F;
                scr(nSuccessful)=CR;
                sw(nSuccessful)=min(1,increment);
            end
        else
            stall(i)=stall(i)+1;
        end
    end

    % Lehmer mean for F, arithmetic mean for CR; only SUCCESSFUL moves.
    if o.UseSuccessHistory && nSuccessful>0
        s=sw(1:nSuccessful);
        w=s/sum(s);
        ff=sf(1:nSuccessful);
        cc=scr(1:nSuccessful);
        MF(memSlot)=sum(w.*ff.^2)/max(eps,sum(w.*ff));
        MCR(memSlot)=sum(w.*cc);
        memSlot=mod(memSlot,H)+1;
    end
    % Online performance learning. Pseudocounts avoid zeroed operators.
    performance=(batchSuccess+0.3)./(batchAttempts+0.6);
    for m=1:3
        if batchAttempts(m)>0
            modeScore(m)=0.86*modeScore(m)+0.14*performance(m);
        end
    end
end

checkpoints=unique([N:N:B,B]);
curve=BestHistory(checkpoints);
recorded=unique([o.RecordEvery:o.RecordEvery:B,B]);
info=struct('Algorithm','NDCSO','Version','1.0-adaptive', ...
    'Evaluations',fes,'CheckpointFEs',checkpoints, ...
    'BestHistory',BestHistory,'FEHistory',1:B, ...
    'RecordedFEs',recorded,'RecordedBest',BestHistory(recorded), ...
    'BestFitness',bestF,'BestPosition',bestX, ...
    'FinalPopulation',bsxfun(@plus,bsxfun(@times,X,span),lb), ...
    'FinalFitness',fitness,'FinalPopulationSize',popN, ...
    'InvalidEvaluations',invalidCount,'RestartCount',restartCount, ...
    'ShrinkEvents',shrinkEvents,'ModeAttempts',modeAttempts, ...
    'ModeSuccesses',modeSuccesses,'ModeEvaluations',modeEvaluations, ...
    'LastModeProbabilities',lastModeProb,'MemoryF',MF,'MemoryCR',MCR, ...
    'CurvatureBank',bank.Curvature,'SpeedBank',bank.RawSpeed, ...
    'EffectiveOptions',o,'LastBestFE',lastBestFE,'Sweeps',sweep);

    function f=evaluate(z,raw)
        if nargin<2, raw=lb+z.*span;end
        f=fobj(raw);
        if ~isnumeric(f) || ~isreal(f) || ~isscalar(f) || ~isfinite(f)
            f=Inf;invalidCount=invalidCount+1;
        else
            f=double(f);
        end
        fes=fes+1;
        if f<bestF
            bestF=f;bestZ=z;bestX=raw;lastBestFE=fes;
        end
        BestHistory(fes)=bestF;
    end
end

function delta2=curved_step(delta,lateral,theta,active)
% Exact circular-arc end displacement in the plane of differential travel.
delta(~active)=0;
s=norm(delta);
if s<1e-14
    delta2=delta;return
end
e=delta/s;
lateral(~active)=0;
n=lateral-dot(lateral,e)*e;
ln=norm(n);
if ln<1e-12
    index=find(active);
    [~,j]=min(abs(e(index)));
    n=zeros(size(e));n(index(j))=1;
    n=n-dot(n,e)*e;
    ln=norm(n);
end
if ln<1e-14
    delta2=delta;return;
end
n=n/ln;
if abs(theta)<1e-7
    a=1-theta^2/6+theta^4/120;
    b=theta/2-theta^3/24;
else
    a=sin(theta)/theta;
    b=(1-cos(theta))/theta;
end
delta2=s*(a*e+b*n);
delta2(~active)=0;
end

function x=reflect_bounds(x,active)
% Repeated mirror reflection: no clipping pile-up on box boundaries.
x=1-abs(1-mod(x,2));
x(~active)=0;
end

function b=expand_bounds(b,D,name)
if ~isnumeric(b) || ~isreal(b) || isempty(b) || any(~isfinite(b(:))) || ...
        ~(isscalar(b)||(isvector(b)&&numel(b)==D))
    error('NDCSO:Bounds','%s must be a finite scalar or length-D vector.',name);
end
if isscalar(b),b=repmat(double(b),1,D);else,b=double(b(:)');end
end

function x=clip(x,lo,hi)
x=min(hi,max(lo,x));
end

function validate_integer(x,mn,name)
if ~isnumeric(x)||~isreal(x)||~isscalar(x)||~isfinite(x)||x~=floor(x)||x<mn
    error('NDCSO:Integer','%s must be an integer >= %d.',name,mn);
end
end

function o=default_options(in,N,T)
if ~isstruct(in)||~isscalar(in)
    error('NDCSO:Options','Options must be a scalar structure.');
end
o=struct('MaxFEs',N*T,'Seed',[],'InitialPopulation',[], ...
    'RecordEvery',N,'ContactPolicy','adaptive','UseCurvature',true, ...
    'UseArchive',true,'UsePopulationReduction',true, ...
    'UseSuccessHistory',true,'UseRefinement',true,'UseRestart',true, ...
    'HistorySize',6,'InitialF',0.60,'InitialCR',0.80, ...
    'FCauchyWidth',0.12,'CRNormalWidth',0.10, ...
    'CurvatureDrag',0.45,'TurnGain',1.80,'MaxTurnAngle',1.25);
names=fieldnames(in);
for j=1:numel(names)
    name=names{j};
    if ~isfield(o,name),error('NDCSO:Options','Unknown option: %s',name);end
    o.(name)=in.(name);
end
validate_integer(o.MaxFEs,N,'MaxFEs');
validate_integer(o.RecordEvery,1,'RecordEvery');
validate_integer(o.HistorySize,1,'HistorySize');
if ~isempty(o.Seed)
    validate_integer(o.Seed,0,'Seed');
    if o.Seed>2^32-1,error('NDCSO:Seed','Seed out of range.');end
end
if ~(ischar(o.ContactPolicy) || (isa(o.ContactPolicy,'string') && isscalar(o.ContactPolicy)))
    error('NDCSO:Options','ContactPolicy must be text.');
end
o.ContactPolicy=lower(char(o.ContactPolicy));
if ~any(strcmp(o.ContactPolicy,{'adaptive','fixed_one','fixed_two','random'}))
    error('NDCSO:Options','Invalid ContactPolicy.');
end
flags={'UseCurvature','UseArchive','UsePopulationReduction', ...
    'UseSuccessHistory','UseRefinement','UseRestart'};
for k=1:numel(flags)
    x=o.(flags{k});
    if ~isscalar(x)||~(islogical(x)||isnumeric(x))||~any(x==[0 1])
        error('NDCSO:Options','Option %s must be true/false.',flags{k});
    end
    o.(flags{k})=logical(x);
end
numericFields={'InitialF','InitialCR','FCauchyWidth','CRNormalWidth', ...
    'CurvatureDrag','TurnGain','MaxTurnAngle'};
for k=1:numel(numericFields)
    v=o.(numericFields{k});
    if ~isnumeric(v)||~isreal(v)||~isscalar(v)||~isfinite(v)||v<0
        error('NDCSO:Options','Invalid option: %s',numericFields{k});
    end
end
if o.InitialF==0||o.InitialF>1||o.InitialCR>1||o.MaxTurnAngle>pi
    error('NDCSO:Options','InitialF, InitialCR or MaxTurnAngle out of range.');
end
end

function model = ndcso_contact_model(mode, contactLocation)
%NDCSO_CONTACT_MODEL Synthetic raphe-contact rigid-body gliding model.
%   M = NDCSO_CONTACT_MODEL(MODE,Q) solves force and torque balance for a
%   dimensionless, analytic raphe. MODE=1 selects one terminal contact
%   segment (1R); MODE=2 selects two active central segments (2R2). Q is a
%   scalar in [0,1] locating the finite contact windows along those regions.
%
%   The equation structure follows Golfier et al., PNAS (2026),
%   doi:10.1073/pnas.2506122123. The quartic geometry and numerical constants
%   below are synthetic design choices, NOT fits to experimental cell data.
%   Both modes use the same geometry, motor speed and quadrature rule.
%   There is no mode-specific imposed curvature or turning-angle constant.
%
%   Coordinates are relative to a fixed cell reference point at [0,0].
%   Raphe: y=0.18*x^4, -1<=x<=-0.08 and 0.08<=x<=1. The two branches are
%   symmetric under x -> -x. Tangential motor speed is +1 in increasing x.
%   A finite contact segment is required to determine translation/rotation.

if nargin ~= 2
    error('NDCSO:ContactModelArguments', 'Provide mode and contactLocation.');
end
if ~isnumeric(mode) || ~isreal(mode) || ~isscalar(mode) || ...
        ~isfinite(mode) || ~(mode == 1 || mode == 2)
    error('NDCSO:ContactMode', 'mode must be the scalar 1 or 2.');
end
if ~isnumeric(contactLocation) || ~isreal(contactLocation) || ...
        ~isscalar(contactLocation) || ~isfinite(contactLocation) || ...
        contactLocation < 0 || contactLocation > 1
    error('NDCSO:ContactLocation', 'contactLocation must be a scalar in [0,1].');
end

amplitude = 0.18;
halfWidth = 0.06;
pointsPerSegment = 65;
motorSpeed = 1;
if mode == 1
    center = 0.77 + 0.16 * contactLocation;
    intervals = [center - halfWidth, center + halfWidth];
else
    center = 0.20 + 0.30 * contactLocation;
    intervals = [-center - halfWidth, -center + halfWidth; ...
                  center - halfWidth,  center + halfWidth];
end

nSegments = size(intervals, 1);
contacts = zeros(nSegments * pointsPerSegment, 2);
tangents = zeros(size(contacts));
weights = zeros(size(contacts, 1), 1);
segmentIndex = zeros(size(weights));
for segment = 1:nSegments
    x = linspace(intervals(segment, 1), intervals(segment, 2), ...
        pointsPerSegment)';
    y = amplitude * x.^4;
    slope = 4 * amplitude * x.^3;
    jacobian = sqrt(1 + slope.^2);
    dx = (intervals(segment, 2) - intervals(segment, 1)) / ...
        (pointsPerSegment - 1);
    w = dx * jacobian;
    w([1, end]) = 0.5 * w([1, end]);
    rows = (segment - 1) * pointsPerSegment + (1:pointsPerSegment);
    contacts(rows, :) = [x, y];
    tangents(rows, :) = [1 ./ jacobian, slope ./ jacobian];
    weights(rows) = w;
    segmentIndex(rows) = segment;
end

x = contacts(:, 1);
y = contacts(:, 2);
L = sum(weights);
mx = sum(weights .* x);
my = sum(weights .* y);
inertia = sum(weights .* (x.^2 + y.^2));
Tx = sum(weights .* tangents(:, 1));
Ty = sum(weights .* tangents(:, 2));
torque = sum(weights .* (x .* tangents(:, 2) - y .* tangents(:, 1)));

% Force balance: integral(v_motor*t + V + omega*J*r) ds = 0.
% Torque balance: integral(r cross (v_motor*t + V + omega*J*r)) ds = 0.
matrix = [L, 0, -my; 0, L, mx; -my, mx, inertia];
rhs = -motorSpeed * [Tx; Ty; torque];
reciprocalCondition = rcond(matrix);
if ~isfinite(reciprocalCondition) || reciprocalCondition < 1e-12
    error('NDCSO:DegenerateContactGeometry', ...
        'The active contact geometry cannot stably determine rigid-body motion.');
end
motion = matrix \ rhs;
velocity = motion(1:2)';
speed = norm(velocity);
if any(~isfinite(motion)) || speed <= sqrt(eps)
    error('NDCSO:DegenerateContactMotion', ...
        'The contact model produced nonfinite or negligible translation.');
end

rapheX = [linspace(-1, -0.08, 201), linspace(0.08, 1, 201)]';
model.Curvature = motion(3) / speed;
model.Speed = speed;
model.Omega = motion(3);
model.Velocity = velocity;
model.Contacts = contacts;
model.Tangents = tangents;
model.Weights = weights;
model.Raphe = [rapheX, amplitude * rapheX.^4];
model.Residual = norm(matrix * motion - rhs) / max(1, norm(rhs));
model.ContactMode = mode;
model.ContactLocation = contactLocation;
model.ContactIntervals = intervals;
model.SegmentIndex = segmentIndex;
model.ReciprocalCondition = reciprocalCondition;
model.ReferencePoint = [0, 0];
model.MotorSpeed = motorSpeed;
model.GeometryAmplitude = amplitude;
model.GeometryDescription = 'Synthetic nondimensional raphe: y=0.18*x^4';
model.SourceDOI = '10.1073/pnas.2506122123';
end
