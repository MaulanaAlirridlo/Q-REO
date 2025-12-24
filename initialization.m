function Positions = initialization(SearchAgents_no, dim, ub, lb, initialPosition)

Boundary_no = size(ub,2); % Jumlah batasan

% Inisialisasi matriks posisi secara acak
Positions = zeros(SearchAgents_no, dim);

% Jika batasan sama untuk semua variabel
if Boundary_no == 1
    Positions = rand(SearchAgents_no, dim) .* (ub - lb) + lb;
else
    % Jika batasan berbeda untuk setiap dimensi
    for i = 1:dim
        ub_i = ub(i);
        lb_i = lb(i);
        Positions(:, i) = rand(SearchAgents_no, 1) .* (ub_i - lb_i) + lb_i;
    end
end

% Jika ada parameter initialPositions, gunakan untuk mengganti sebagian posisi awal
if nargin == 5 && ~isempty(initialPosition)
    numInit = min(size(initialPosition, 1), SearchAgents_no); % Pastikan tidak lebih dari SearchAgents_no
    Positions(1:numInit, :) = initialPosition(1:numInit, :); % Gantikan individu awal dengan yang diberikan
end

end
