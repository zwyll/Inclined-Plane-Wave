clc;clear;close all;

%% Input

wave_type = 'SV';

% 1) update the Disp, Velo, Acce, t and dt info
Data=readmatrix("Northridge.csv");
t = Data(:,1)';
dt = t(2)-t(1);

Acce = Data(:,2)*9.81;
Velo = cumtrapz(t,Acce);
Disp = cumtrapz(t,Velo);

% 2) update the Layer info
% [Thickness, Density, Vs, Poisson's Ratio] from top to bottom layers        
Layer_info =  [40,  1600,  250, 0.35, 0.05;
               40,  1800,  500, 0.30, 0.05;
               170, 2000,  1000, 0.25, 0.02;
               700, 2000,  1000, 0.25, 0.02];

% 3) update the save results file name (.mat)
filename = 'DRM_input_data.mat';

% 4) update the t_int
t_int  = t; % Time series used for interpolation

% 5) update the angle
angle_h = 45;
angle_v = 60;

% 6) update the coords of points
coords = [0 0 0]; % Coords of query point 
Node_0 = [-250 -400 -250]; % Coords of initiation point where incident wave enters the computational domain
Surface_z = 0; % Vertical coords of surface


%% Calculate Soil Properties

n = length(t)*2;
f = linspace(0,1,n)/dt;

Disp_FFT = fft(Disp,n);
Velo_FFT = fft(Velo,n);
Acce_FFT = fft(Acce,n);

nu = Layer_info(:,4);
G = Layer_info(:,2).*Layer_info(:,3).^2;
E = G*2.*(1+nu);
L = E.*nu./(1+nu)./(1-2*nu);
Vs = Layer_info(:,3);
Vp = sqrt(2*(1-nu)./(1-2*nu)).*Vs;


Vs = Vs.*(1+1i*Layer_info(:,5));
Vp = Vp.*(1+1i*Layer_info(:,5));

G = G.*(1+2*1i*Layer_info(:,5));
E = E.*(1+2*1i*Layer_info(:,5));
L = L.*(1+2*1i*Layer_info(:,5));


h = Layer_info(:,1);
n_Layer = size(Layer_info,1);

K = eye(4);

%% Computer Q matrix


for ii = 1:n

    n_Acce = ii;
    omega = 2*pi*f(n_Acce);
    
    K = eye(4);
    
    for i = size(Layer_info,1):-1:1

        if i == size(Layer_info,1)
            if strcmp(wave_type,'SV')
                beta(i) = angle_v;   
                alpha(i) = asind(Vp(i)/Vs(i)*sind(beta(i)));
            elseif strcmp(wave_type,'P')
                alpha(i) = angle_v;   
                beta(i) = asind(Vs(i)/Vp(i)*sind(alpha(i)));
            else
                error('Wave type is not correct!')
            end
        else
            beta(i) = asind(Vs(i)/Vs(i+1)*sind(beta(i+1)));
            alpha(i) = asind(Vp(i)/Vs(i)*sind(beta(i)));
        end
        
        alpha(i) = conj(alpha(i));
        beta(i) = conj(beta(i));

        kx = omega*sind(beta(i))/Vs(i);

        kpz = omega*cosd(alpha(i))/Vp(i);
        ksz = omega*cosd(beta(i))/Vs(i);

        P = -L(i)*kx^2 - (L(i)+2*G(i))*kpz^2;
        eta = G(i)*(ksz^2-kx^2);

        Q{i} = [       -1j*kx*1j*omega         -1j*kx*1j*omega        -1j*ksz*1j*omega         1j*ksz*1j*omega;
                       1j*kpz*1j*omega        -1j*kpz*1j*omega         -1j*kx*1j*omega         -1j*kx*1j*omega;
                            P              P  2*G(i)*ksz*kx -2*G(i)*ksz*kx;
                2*G(i)*kpz*kx -2*G(i)*kpz*kx            eta            eta];  

        d_unit{i}(:,ii) = [exp(1j*kpz); exp(-1j*kpz); exp(1j*ksz); exp(-1j*ksz)];

        if i ~= size(Layer_info,1)
            d{i} = diag([exp(1j*kpz*h(i)), exp(-1j*kpz*h(i)) exp(1j*ksz*h(i)) exp(-1j*ksz*h(i))]);
            
            if omega == 0
                T{i} = eye(4);
            else
                T{i} = pinv(Q{i+1})*Q{i}*d{i};
            end
            K = K*T{i};
        else
            if strcmp(wave_type,'SV')
                if omega == 0
                    Es_n1 = 0;
                else
                    Es_n1 = (Velo_FFT(n_Acce))*cosd(angle_v)/ksz/omega;
                end
    
                Ep_n1 = 0;
            end

            if strcmp(wave_type,'P')
                if omega == 0
                    Ep_n1 = 0;
                else
                    Ep_n1 = (Velo_FFT(n_Acce))*cosd(angle_v)/kpz/omega;
                end
    
                Es_n1 = 0;
            end

        end

        if i == 1
            P1 = P;
            kx1 = kx;
            kpz1 = kpz;
            ksz1 = ksz;
        end
        
        Kx(i) = kx;
        Kpz(i) = kpz;
        Ksz(i) = ksz;

    end

    K1 = [             P1               P1     2*G(1)*ksz1*kx1    -2*G(1)*ksz1*kx1;
          2*G(1)*kpz1*kx1 -2*G(1)*kpz1*kx1 G(1)*(ksz1^2-kx1^2) G(1)*(ksz1^2-kx1^2)];

    K2 = [1 0 0 0;
          0 0 1 0];

    if omega == 0  
        E_1_n1 = zeros(8,1);
    else
        E_1_n1 = pinv([K diag([-1 -1 -1 -1]);K1 zeros(2,4); zeros(2,4) K2])*[zeros(4,1); zeros(2,1); Ep_n1; Es_n1];
    end


    E1 = E_1_n1(1:4);
    En1 = E_1_n1(5:8);
    En1(1) = Ep_n1;
    En1(3) = Es_n1;
    E_vec{1,ii} = E1;
    E_vec{n_Layer,ii} = En1;
    
    u{n_Layer}(:,ii) = [Q{n_Layer}(1,1)*En1(1); Q{n_Layer}(1,2)*En1(2); Q{n_Layer}(1,3)*En1(3); Q{n_Layer}(1,4)*En1(4)];
    w{n_Layer}(:,ii) = [Q{n_Layer}(2,1)*En1(1); Q{n_Layer}(2,2)*En1(2); Q{n_Layer}(2,3)*En1(3); Q{n_Layer}(2,4)*En1(4)];

    for i = 1:n_Layer-1
        if i >= 2
            E_vec{i,ii} = (T{i-1}*E_vec{i-1,ii});
        end

        u{i}(:,ii) = [Q{i}(1,1)*E_vec{i,ii}(1); Q{i}(1,2)*E_vec{i,ii}(2); Q{i}(1,3)*E_vec{i,ii}(3); Q{i}(1,4)*E_vec{i,ii}(4)];
        w{i}(:,ii) = [Q{i}(2,1)*E_vec{i,ii}(1); Q{i}(2,2)*E_vec{i,ii}(2); Q{i}(2,3)*E_vec{i,ii}(3); Q{i}(2,4)*E_vec{i,ii}(4)];
    end
    
    
end


for i = size(Layer_info,1):-1:1
    ut{i} = real(ifft(u{i},n,2,'symmetric'));
    wt{i} = real(ifft(w{i},n,2,'symmetric'));
end

%% Save results

save(filename,'ut','wt','u','w','d_unit','t','dt','Layer_info','angle_v','angle_h','wave_type');

%% Plot Results

[U,V,W] = fun_GetResponse_layer_3D(t,t_int,coords,angle_h,angle_v,Node_0,Surface_z,Layer_info,ut,wt,d_unit,u,w,wave_type);

figure;
subplot(3,3,1)
plot(t_int,U(1,:))
ylabel('Ux (m)')
set(gca,'fontsize',22)
subplot(3,3,2)
plot(t_int,V(1,:))
ylabel('Uy (m)')
set(gca,'fontsize',22)
subplot(3,3,3)
plot(t_int,W(1,:))
ylabel('Uz (m)')
set(gca,'fontsize',22)

subplot(3,3,4)
plot(t_int,U(2,:))
ylabel('Vx (m/s)')
set(gca,'fontsize',22)
subplot(3,3,5)
plot(t_int,V(2,:))
ylabel('Vy (m/s)')
set(gca,'fontsize',22)
subplot(3,3,6)
plot(t_int,W(2,:))
ylabel('Vz (m/s)')
set(gca,'fontsize',22)

subplot(3,3,7)
plot(t_int,U(3,:))
xlabel('Time (s)')
ylabel('Ax (m/s^2)')
set(gca,'fontsize',22)
subplot(3,3,8)
plot(t_int,V(3,:))
xlabel('Time (s)')
ylabel('Ay (m/s^2)')
set(gca,'fontsize',22)
subplot(3,3,9)
plot(t_int,W(3,:))
xlabel('Time (s)')
ylabel('Az (m/s^2)')
set(gca,'fontsize',22)


