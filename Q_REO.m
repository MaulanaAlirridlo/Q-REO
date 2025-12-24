function [Bestscore,Bestposition,Convergence_curve]=Q_REO(N,Max_iter,lb,ub,dim,fobj)
    X = lb + rand(N, dim) .* (ub - lb);

    fX = zeros(N, 1);
    for i = 1:N
        fX(i) = fobj(X(i,:));
    end
    
    QRX = zeros(N, dim);
    for i = 1:N
        for j = 1:dim
            Md = mean(X(:, j));         
            r = rand();                 
            if X(i,j) < Md
                QRX(i,j) = X(i,j) + r * (Md - X(i,j));  
            else
                QRX(i,j) = Md + r * (X(i,j) - Md);      
            end
        end
    end
    
    fQRX = zeros(N, 1);
    for i = 1:N
        fQRX(i) = fobj(QRX(i,:));
    end
    
    for i = 1:N
        if fQRX(i) < fX(i)
            X(i,:) = QRX(i,:);
            fX(i) = fQRX(i);
        end
    end

    [bestFitness, bestIdx] = min(fX);
    initialPosition = X(bestIdx, :);

    [Bestscore,Bestposition,Convergence_curve] = Hybrid_RRTO_ESOA_EAO(N,Max_iter,lb,ub,dim,fobj, initialPosition);
end