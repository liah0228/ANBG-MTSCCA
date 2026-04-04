% --------------------------------------------------
% - 基于自适应邻居二部图的阿尔茨海默病多任务稀疏典型相关分析的算法核心部分(ANBG-MTSCCA)
% Author: Yuqian He, hyq@my.swjtu.edu.cn
% @ Southwest Jiaotong University
% --------------------------------------------------

function [S,W,B,Theta,output] = ANBG_MTSCCA(data, opts)
% data：包含训练数据的结构体，包含 X 和多个 Y 数据
% opts：包含算法超参数的结构体
%%
% 数据初始化部分
% 真实ADNI数据集
X = data.X;  % SNP数据
Y{1} = data.Y{1};  % PET-AV45成像数据
Y{2} = data.Y{2};  % PET-FDG成像数据
Y{3} = data.Y{3};  % PET-VBM成像数据
z = data.z;  % 诊断标签

n = size(X,1);  % 样本数量
p = size(X, 2);   % SNP特征矩阵 X 的列数，即特征维度 p
q1 = size(Y{1}, 2);  % QT的第一模态的维度 q1
q2 = size(Y{2}, 2);  % QT的第二模态的维度 q2
q3 = size(Y{3}, 2);  % QT的第三模态的维度 q3

% SNP原来的规范权重U被分解为S和W
S = ones(p,3);
W = ones(p,3);
% QT原来的规范权重V被分解为B和Theta
% {1}为AV45，{2}为FDG，{3}为VBM
B{1} = ones(q1,1);
Theta{1} = ones(q1,1);
B{2} = ones(q2,1);
Theta{2} = ones(q2,1);
B{3} = ones(q3,1);
Theta{3} = ones(q3,1);

% 设置超参数：控制正则化和模型的稀疏性
gama1 = opts.gama1;
gama2 = opts.gama2;
eta_1 = opts.eta1;
eta_2 = opts.eta2;
lambda_w = opts.lambda.w;
lambda_theta = opts.lambda.theta;
lambda_mu = opts.lambda.mu;
beta_b = opts.beta.b;
beta_s = opts.beta.s;

% 设置停止条件
max_Iter = 50;  % 最大迭代次数
t = 0;  % 当前迭代次数
tol = 1e-5;  % 停止阈值
obj = zeros(max_Iter,1);  % 目标函数值
stop_s = inf;
stop_w = inf;
stop_b = inf;
stop_theta = inf;
XX = X' * X;  % SNP数据的相关矩阵
% XX、XY 和 YY 是SNP数据和QT数据之间的相关矩阵，为后续的计算做准备
for i = 1 : 3
    XY{i} = X' * Y{i};
    YY{i} = Y{i}' * Y{i};
    YX{i} = XY{i}';
    H{i} = rand(p,p);  % 初始化图自表达矩阵
end

% 如果输入参数是cell类型，则转换为矩阵
% for i = 1:3
%     if iscell(B{i})
%         B{i} = cell2mat(B{i});
%     end
%     if iscell(Theta{i})
%         Theta{i} = cell2mat(Theta{i});
%     end
% end

% 对 S,W 和 B,Theta 进行初始化缩放处理，确保每列的范数为1
for i = 1:3
    % 缩放S和W
    S_ = S(:,i);
    W_ = W(:,i);
    scale1 = sqrt((S_+W_)' * XX * (S_+W_));
    S(:,i) = S(:,i) ./ scale1;  % 缩放S的每一列
    W(:,i) = W(:,i) ./ scale1;  % 缩放W的每一列
    % 缩放B和Theta
    B_ = B{i};
    Theta_ = Theta{i};
    scale2 = sqrt((B_+Theta_)' * YY{i} * (B_+Theta_));
    B{i} = B{i} ./ scale2;  % 缩放B的每一列
    Theta{i} = Theta{i} ./ scale2;  % 缩放Theta的每一列
end

% 初始化锚图部分和拉普拉斯矩阵
% idx_z = (z == z');  % 生成逻辑矩阵，当标签相等时为true
% distX(~idx_z) = inf;  % 标签不同的样本对，距离设置为无穷大
% [distX1,idx] = sort(distX,2);  % 对每一行进行排序，得到排序后的距离和索引
P = rand(n,p);
Lm = ones(p,p);
Anchor = constructAnchorGraph_X(X,1);


% 开始循环迭代，每次迭代更新 S,W 和 B,Theta以及P，直到达到最大迭代次数或误差小于阈值
while(t<max_Iter && (stop_s>tol || stop_w>tol || stop_b>tol || stop_theta>tol))
    t = t + 1;
    S_old = S;
    W_old = W;
    B_old = B;
    Theta_old = Theta;
    % fprintf("这是迭代优化算法的第%d次循环\n",t);

    %% 更新S和W
    d1 = updateD(S);  % L21-norm
    D1 = diag(d1);
    for i = 1:3
        l1_norm = sum(abs(W), 2);
        d2 = updateD(l1_norm);  % L11-norm
        D2 = diag(d2);
        % XX的维度为p×p, D1的维度为p×p
        Fs = XX + beta_s * D1 + lambda_mu * Lm;  % 矩阵
        % XY{i}的维度为p×q, B{i}+Theta{i}的维度为q×1, W(:,i)的维度为p×1
        bs = XY{i} * (B{i}+Theta{i}) - 0.5 * gama1 * W(:,i);  % 向量
        S(:,i) = (Fs + 1e-3 * eye(size(Fs))) \ bs;
        S(:,i) = 1e-3 * S(:,i);

%         if any(isnan(Fs(:))) || any(isinf(Fs(:))) || any(isnan(bs(:))) || any(isinf(bs(:)))
%             error('Input matrices contain NaN or Inf values.');
%         end
% 
%         if size(Fs,1) ~= size(Fs,2) || size(Fs,1) ~= size(bs,1)
%             error('Matrix dimensions are incorrect: Fs should be square and match bs size.');
%         end
% 
%         if abs(det(Fs)) < 1e-10
%             warning('Fs is nearly singular, using pseudo-inverse instead.');
%             S(:,i) = pinv(Fs) * bs;
%         elseif cond(Fs) > 1e10
%             warning('Fs is ill-conditioned, applying Tikhonov regularization.');
%             S(:,i) = (Fs + 1e-6 * eye(size(Fs))) \ bs;
%         else
%             S(:,i) = Fs \ bs;
%         end

        % XX的维度为p×p, D1的维度为p×p
        Fw = XX + lambda_w * D2 + lambda_mu * Lm;
        bw = XY{i} * (B{i}+Theta{i}) - 0.5 * gama1 * S(:,i);
        W(:,i) = (Fw + 1e-3 * eye(size(Fw))) \ bw;
        W(:,i) = 1e-3 * W(:,i);
        
%         % 检查 Fw 和 bw 是否包含 NaN 或 Inf
%         if any(isnan(Fw(:))) || any(isinf(Fw(:))) || any(isnan(bw(:))) || any(isinf(bw(:)))
%             error('Input matrices contain NaN or Inf values.');
%         end
% 
%         % 检查 Fw 是否是方阵，且行数与 bw 兼容
%         if size(Fw,1) ~= size(Fw,2) || size(Fw,1) ~= size(bw,1)
%             error('Matrix dimensions are incorrect: Fw should be square and match bw size.');
%         end
% 
%         % 检查 Fw 是否是奇异矩阵
%         if abs(det(Fw)) < 1e-10
%             warning('Fw is nearly singular, using pseudo-inverse instead.');
%             W(:,i) = pinv(Fw) * bw;  % 使用伪逆计算
%         elseif cond(Fw) > 1e10
%             % 检查条件数，如果 Fw 过于病态，则进行正则化处理
%             warning('Fw is ill-conditioned, applying Tikhonov regularization.');
%             W(:,i) = (Fw + 1e-6 * eye(size(Fw))) \ bw;  % 加入正则化项以提高数值稳定性
%         else
%             % 正常情况下进行求解
%             W(:,i) = Fw \ bw;
%         end

    end
    % 对每列 S 和每列 W 进行缩放，使其范数为1
    S_ = S(:,i);
    W_ = W(:,i);
    scale1 = sqrt((S_+W_)' * XX * (S_+W_));
    S(:,i) = S(:,i) ./ scale1;  % 缩放S的每一列
    W(:,i) = W(:,i) ./ scale1;  % 缩放W的每一列

    %% 更新B和Theta
    % ---------- B1和Theta1 ---------- (AV45)
    d31 = 1 ./ sqrt(sum(B{1} .^ 2, 2) + eps);  % l21-norm
    D31 = diag(d31);
    % YY{1}的维度为q×q, D31的维度为q×q
    Fb1 = 2 * YY{1} + beta_b * D31;  % 矩阵
    % YX{1}的维度为q×p, S(:,1)+W(:,1)的维度为p×1, Y{1}'的维度为q×n, z的维度为n×1,
    % Theta{1}的维度为q×1
    bb1 = YX{1} * (S(:,1)+W(:,1)) + Y{1}' * z - 0.5 * gama2 * Theta{1};  % 向量
    B{1} = Fb1 \ bb1;
    d41 = updateD(Theta{1});  % l11-norm
    D41 = diag(d41);
    % YY{1}的维度为q×q, D41的维度为q×q
    Ft1 = 2 * YY{1} + lambda_theta * D41;
    % B{1}的维度为q×1
    bt1 = YX{1} * (S(:,1)+W(:,1)) + Y{1}' * z - 0.5 * gama2 * B{1};
    Theta{1} = (Ft1 + 1e-3 * eye(size(Ft1))) \ bt1;
    Theta{1} = 1e-3 * Theta{1};

%     % 检查 Ft1 和 bt1 是否包含 NaN 或 Inf
%     if any(isnan(Ft1(:))) || any(isinf(Ft1(:))) || any(isnan(bt1(:))) || any(isinf(bt1(:)))
%         error('Input matrices contain NaN or Inf values.');
%     end
% 
%     % 检查 Ft1 是否是方阵，且行数与 bt1 兼容
%     if size(Ft1,1) ~= size(Ft1,2) || size(Ft1,1) ~= size(bt1,1)
%         error('Matrix dimensions are incorrect: Ft1 should be square and match bt1 size.');
%     end
% 
%     % 检查 Ft1 是否是奇异矩阵
%     if abs(det(Ft1)) < 1e-10
%         warning('Ft1 is nearly singular, using pseudo-inverse instead.');
%         Theta{1} = pinv(Ft1) * bt1;  % 使用伪逆计算
%     elseif cond(Ft1) > 1e10
%         % 检查条件数，如果 Ft1 过于病态，则进行正则化处理
%         warning('Ft1 is ill-conditioned, applying Tikhonov regularization.');
%         Theta{1} = (Ft1 + 1e-6 * eye(size(Ft1))) \ bt1;  % 加入正则化项以提高数值稳定性
%     else
%         % 正常情况下进行求解
%         Theta{1} = Ft1 \ bt1;
%     end

    % 对每列 B{1}和Theta{1} 进行缩放，使其范数为1
    
    B_ = B{1};
    Theta_ = Theta{1};
    scale2 = sqrt((B_+Theta_)' * YY{1} * (B_+Theta_));
    B{1} = B{1} ./ scale2;  % 缩放B的每一列
    Theta{1} = Theta{1} ./ scale2;  % 缩放Theta的每一列

    % ---------- B2和Theta2 ---------- (FDG)
    d32 = 1 ./ sqrt(sum(B{2} .^ 2, 2) + eps);  % l21-norm
    D32 = diag(d32);
    % YY{2}的维度为q×q, D32的维度为q×q
    Fb2 = 2 * YY{2} + beta_b * D32;  % 矩阵
    % YX{2}的维度为q×p, S(:,2)+W(:,2)的维度为p×1, Y{2}'的维度为q×n, z的维度为n×1,
    % Theta{2}的维度为q×1
    bb2 = YX{2} * (S(:,2)+W(:,2)) + Y{2}' * z - 0.5 * gama2 * Theta{2};  % 向量
    B{2} = Fb2 \ bb2;
    d42 = updateD(Theta{2});  % l11-norm
    D42 = diag(d42);
    % YY{2}的维度为q×q, D42的维度为q×q
    Ft2 = 2 * YY{2} + lambda_theta * D42;
    % B{2}的维度为q×1
    bt2 = YX{2} * (S(:,2)+W(:,2)) + Y{2}' * z - 0.5 * gama2 * B{2};
    Theta{2} = (Ft2 + 1e-3 * eye(size(Ft2))) \ bt2;
    Theta{2} = 1e-3 * Theta{2};

%     % 检查 Ft2 和 bt2 是否包含 NaN 或 Inf
%     if any(isnan(Ft2(:))) || any(isinf(Ft2(:))) || any(isnan(bt2(:))) || any(isinf(bt2(:)))
%         error('Input matrices contain NaN or Inf values.');
%     end
% 
%     % 检查 Ft2 是否是方阵，且行数与 bt2 兼容
%     if size(Ft2,1) ~= size(Ft2,2) || size(Ft2,1) ~= size(bt2,1)
%         error('Matrix dimensions are incorrect: Ft2 should be square and match bt2 size.');
%     end
% 
%     % 检查 Ft2 是否是奇异矩阵
%     if abs(det(Ft2)) < 1e-10
%         warning('Ft2 is nearly singular, using pseudo-inverse instead.');
%         Theta{2} = pinv(Ft2) * bt2;  % 使用伪逆计算
%     elseif cond(Ft2) > 1e10
%         % 检查条件数，如果 Ft2 过于病态，则进行正则化处理
%         warning('Ft2 is ill-conditioned, applying Tikhonov regularization.');
%         Theta{2} = (Ft2 + 1e-6 * eye(size(Ft2))) \ bt2;  % 加入正则化项以提高数值稳定性
%     else
%         % 正常情况下进行求解
%         Theta{2} = Ft2 \ bt2;
%     end

    % 对每列 B{2}和Theta{2} 进行缩放，使其范数为1
    B_ = B{2};
    Theta_ = Theta{2};
    scale2 = sqrt((B_+Theta_)' * YY{2} * (B_+Theta_));
    B{2} = B{2} ./ scale2;  % 缩放B的每一列
    Theta{2} = Theta{2} ./ scale2;  % 缩放Theta的每一列

    % ---------- B3和Theta3 ---------- (VBM)
    d33 = 1 ./ sqrt(sum(B{3} .^ 2, 2) + eps);  % l21-norm
    D33 = diag(d33);
    % YY{3}的维度为q×q, D33的维度为q×q
    Fb3 = 2 * YY{3} + beta_b * D33;  % 矩阵
    % YX{1}的维度为q×p, S(:,3)+W(:,3)的维度为p×1, Y{3}'的维度为q×n, z的维度为n×1,
    % Theta{1}的维度为q×1
    bb3 = YX{3} * (S(:,3)+W(:,3)) + Y{3}' * z - 0.5 * gama2 * Theta{3};  % 向量
    B{3} = Fb3 \ bb3;
    d43 = updateD(Theta{3});  % l11-norm
    D43 = diag(d43);
    % YY{3}的维度为q×q, D43的维度为q×q
    Ft3 = 2 * YY{3} + lambda_theta * D43;
    % B{3}的维度为q×1
    bt3 = YX{3} * (S(:,3)+W(:,3)) + Y{3}' * z - 0.5 * gama2 * B{3};
    Theta{3} = (Ft3 + 1e-3 * eye(size(Ft3))) \ bt3;
    Theta{3} = 1e-3 * Theta{3};

%     % 检查 Ft3 和 bt3 是否包含 NaN 或 Inf
%     if any(isnan(Ft3(:))) || any(isinf(Ft3(:))) || any(isnan(bt3(:))) || any(isinf(bt3(:)))
%         error('Input matrices contain NaN or Inf values.');
%     end
% 
%     % 检查 Ft3 是否是方阵，且行数与 bt3 兼容
%     if size(Ft3,1) ~= size(Ft3,2) || size(Ft3,1) ~= size(bt3,1)
%         error('Matrix dimensions are incorrect: Ft3 should be square and match bt3 size.');
%     end
% 
%     % 检查 Ft3 是否是奇异矩阵
%     if abs(det(Ft3)) < 1e-10
%         warning('Ft3 is nearly singular, using pseudo-inverse instead.');
%         Theta{3} = pinv(Ft3) * bt3;  % 使用伪逆计算
%     elseif cond(Ft3) > 1e10
%         % 检查条件数，如果 Ft3 过于病态，则进行正则化处理
%         warning('Ft3 is ill-conditioned, applying Tikhonov regularization.');
%         Theta{3} = (Ft3 + 1e-6 * eye(size(Ft3))) \ bt3;  % 加入正则化项以提高数值稳定性
%     else
%         % 正常情况下进行求解
%         Theta{3} = Ft3 \ bt3;
%     end

    % 对每列 B{3}和Theta{3} 进行缩放，使其范数为1
    B_ = B{3};
    Theta_ = Theta{3};
    scale2 = sqrt((B_+Theta_)' * YY{3} * (B_+Theta_));
    B{3} = B{3} ./ scale2;  % 缩放B的每一列
    Theta{3} = Theta{3} ./ scale2;  % 缩放Theta的每一列

    %% 更新P
    % Lm最后的维度为p×p
    [P,Lm] = AnchorGraph(X,Anchor,9,0,10);
    % 确保 Lm 是正定且对称的
    Lm = (Lm + Lm') / 2;
    Lm = Lm + 1e-3 * eye(size(Lm,1));

    %% 更新H
    for i = 1:3
        % d5的维度为n×1, D5的维度为n×n
        d5 = 1 ./ (sqrt(sum((X - X*H{i}).^2, 2)) + eps);
        D5 = diag(d5);
        % H{i}的维度为p×p, l1-norm的维度为p×1, d6的维度为p×1, D6的维度为p×p
        l1_norm = sum(abs(H{i}), 2);
        d6 = updateD(l1_norm);  % L11-norm
        D6 = diag(d6);
        % Fh的维度为p×p, bh的维度为p×p
        Fh = X' * D5 * X + eta_1 * D6;
        bh = X' * D5 * X;
        % H{i}的维度为p×p
        H{i} = (Fh + 1e-3 * eye(size(Fh))) \ bh;
        H{i} = 1e-3 * H{i};

%         % 检查 Fh 和 bh 是否包含 NaN 或 Inf
%         if any(isnan(Fh(:))) || any(isinf(Fh(:))) || any(isnan(bh(:))) || any(isinf(bh(:)))
%             error('Input matrices contain NaN or Inf values.');
%         end
% 
%         % 检查 Fh 是否是方阵，且行数与 bh 兼容
%         if size(Fh,1) ~= size(Fh,2) || size(Fh,1) ~= size(bh,1) || size(Fh,2) ~= size(bh,2)
%             error('Matrix dimensions are incorrect: Fh should be square and match bh size.');
%         end
% 
%         % 检查 Fh 是否是奇异矩阵
%         if abs(det(Fh)) < 1e-10
%             warning('Fh is nearly singular, using pseudo-inverse instead.');
%             H{i} = pinv(Fh) * bh;  % 使用伪逆计算
%         elseif cond(Fh) > 1e10
%             % 检查条件数，如果 Fh 过于病态，则进行正则化处理
%             warning('Fh is ill-conditioned, applying Tikhonov regularization.');
%             H{i} = (Fh + 1e-6 * eye(size(Fh))) \ bh;  % 加入正则化项以提高数值稳定性
%         else
%             % 正常情况下进行求解
%             H{i} = Fh \ bh;
%         end
    end

    % 每次循环更新目标函数值，用作收敛性分析
    obj(t) = compute_obj(X,Y,z,S,W,B,Theta,P,H,Lm,opts);

end
output.obj = obj;
output.P = P;
output.H = H;
output.Lm = Lm;
end