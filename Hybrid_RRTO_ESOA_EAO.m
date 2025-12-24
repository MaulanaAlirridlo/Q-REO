function [Bestscore,Bestposition,Convergence_curve]=Hybrid_RRTO_ESOA_EAO(N,Max_iter,lb,ub,dim,fobj, initialPosition)

Bestposition=zeros(1,dim);
Bestscore=inf;
if nargin == 7 && ~isempty(initialPosition)
    Pop=initialization(N,dim,ub,lb, initialPosition);
else
    Pop=initialization(N,dim,ub,lb);
end

Lb=lb.*ones(1,dim);
Ub=ub.*ones(1,dim);
hop = ub - lb;
EC = 0.1;
range_size = max(ub - lb);

it=1;
Convergence_curve=zeros(1,Max_iter);
Currentscore=zeros(1,N);

evaluation_counts = zeros(1, Max_iter);
method_usage = zeros(1, 6);

for i=1:N
    Currentscore(1,i)=fobj(Pop(i,:));
    if Currentscore(1,i)<Bestscore
        Bestscore=Currentscore(1,i);
        Bestposition=Pop(i,:);
    end
end

substrate_cache = cell(Max_iter, N);
for iter = 1:Max_iter
    for i = 1:N
        temp_perm = randperm(N, 2);
        while any(temp_perm == i)
            temp_perm = randperm(N, 2);
        end
        substrate_cache{iter, i} = temp_perm;
    end
end

apply_bounds = @(x) max(min(x, ub), lb);

while it <= Max_iter
    if it < 0.3 * Max_iter
        improvement_threshold = 5e-6 * range_size;
        min_improvement_ratio = 5e-4 * range_size;
    else
        improvement_threshold = 1e-10 * range_size;
        min_improvement_ratio = 1e-9 * range_size;
    end
    
    AF = sqrt(it / Max_iter);
    k = log(Max_iter - it)/log(Max_iter);
    F = (rand-0.5)*2*cos((pi*it/(Max_iter/10)))*(1-it/Max_iter);
    E = (it/Max_iter)^(1/3);
    
    E_10 = E/10;
    E_50 = E/50;
    E_20 = E/20;
    E_100 = E/100;
    
    total_evaluations = 0; 
    
    for i=1:N
        current_fitness = Currentscore(1,i);
        current_position = Pop(i,:);
        best_candidate = current_position;
        best_fitness = current_fitness;
        
        adaptive_threshold = max(improvement_threshold, ...
                               abs(current_fitness) * min_improvement_ratio);
        
        method_order = randperm(6);
        
        for method_idx = method_order
            candidate_position = [];
            
            switch method_idx
                case 1
                    candidate_position = generate_method1(current_position, Bestposition, ...
                                                        hop, k, F, E, it, Max_iter, apply_bounds);
                    
                case 2 
                    candidate_position = generate_method2(current_position, hop, it, Max_iter, apply_bounds);
                    
                case 3
                    candidate_position = generate_method3(current_position, Bestposition, apply_bounds);
                    
                case 4
                    candidate_position = generate_method4(current_position, Bestposition, AF, apply_bounds);
                    
                case 5
                    Substrates = substrate_cache{it, i};
                    candidate_position = generate_method5(current_position, Bestposition, ...
                                                        Pop, Substrates, EC, AF, apply_bounds);
                    
                case 6
                    Substrates = substrate_cache{it, i};
                    candidate_position = generate_method6(current_position, Bestposition, ...
                                                        Pop, Substrates, EC, AF, apply_bounds);
            end
          
            candidate_fitness = fobj(candidate_position);
            total_evaluations = total_evaluations + 1;
            method_usage(method_idx) = method_usage(method_idx) + 1;
            
            improvement = current_fitness - candidate_fitness;
            
            if improvement > adaptive_threshold
                best_candidate = candidate_position;
                best_fitness = candidate_fitness;
                
                break;
            elseif candidate_fitness < best_fitness
                best_candidate = candidate_position;
                best_fitness = candidate_fitness;
            end
        end
        
        if best_fitness < current_fitness
            Pop(i,:) = best_candidate;
            Currentscore(1,i) = best_fitness;
            
            if best_fitness < Bestscore
                Bestscore = best_fitness;
                Bestposition = best_candidate;
            end
        end
    end
    
    evaluation_counts(it) = total_evaluations;
    Convergence_curve(it) = Bestscore;
    
    it = it + 1;
end

end


function x_new = generate_method1(x_current, x_best, hop, k, F, E, it, Max_iter, apply_bounds)
    dim = length(x_current);
    x_new = x_current;
    
    E_10 = E/10;
    E_50 = E/50;
    E_20 = E/20;
    E_100 = E/100;
    
    r1 = rand(1, dim);
    r2 = rand(1, dim);
    r3 = rand(1, dim);
    
    mask1 = r1 < k;
    S1 = (r1 - k/2) .* hop * k/10;
    x_new = x_new + S1 .* mask1;
    
    mask2 = r2 < E_10;
    if any(mask2)
        a = r2(mask2) - 0.05;
        b = exp(cos(pi*(1-(1/it))));
        S2 = exp(b)*cos(2*pi*a).*abs(x_best(mask2)-x_current(mask2));
        x_new(mask2) = x_best(mask2) + 5*(r2(mask2)-E_20).*(S2);
    end
    
    mask3 = r3 < E_50;
    S3 = k*F*hop;
    x_new = x_new + (r3-E_100).*S3.*mask3;
    
    x_new = apply_bounds(x_new);
end

function x_new = generate_method2(x_current, hop, it, Max_iter, apply_bounds)
    dim = length(x_current);
    g = rand(1, dim);
    x_new = x_current + exp(-it/(0.1*Max_iter)) * 0.1 * hop .* g;
    x_new = apply_bounds(x_new);
end

function x_new = generate_method3(x_current, x_best, apply_bounds)
    d = x_best - x_current;
    r1 = rand(1, length(x_current));
    r2 = rand(1, length(x_current));
    x_new = (1-r1-r2).*x_current + r1.*d + r2.*d;
    x_new = apply_bounds(x_new);
end

function x_new = generate_method4(x_current, x_best, AF, apply_bounds)
    dim = length(x_current);
    x_new = (x_best - x_current) + rand(1, dim) .* sin(AF * x_current);
    x_new = apply_bounds(x_new);
end

function x_new = generate_method5(x_current, x_best, Pop, Substrates, EC, AF, apply_bounds)
    dim = length(x_current);
    S1 = Pop(Substrates(1), :);
    S2 = Pop(Substrates(2), :);
    S_diff = S1 - S2;
    best_diff = x_best - x_current;
    
    scA1 = EC + (1-EC)*rand(1, dim);
    exA = (EC + (1-EC)*rand(1, dim)) .* AF;
    x_new = x_current + scA1 .* S_diff + exA .* best_diff;
    x_new = apply_bounds(x_new);
end

function x_new = generate_method6(x_current, x_best, Pop, Substrates, EC, AF, apply_bounds)
    S1 = Pop(Substrates(1), :);
    S2 = Pop(Substrates(2), :);
    S_diff = S1 - S2;
    best_diff = x_best - x_current;
    
    scB1 = EC + (1-EC)*rand();
    exB = (EC + (1-EC)*rand()) * AF;
    x_new = x_current + scB1 .* S_diff + exB .* best_diff;
    x_new = apply_bounds(x_new);
end