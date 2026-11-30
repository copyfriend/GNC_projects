%% Civil Earth-observation satellite: single-axis attitude estimation
% Compare gyro-only integration, an angle-only Kalman filter, and an
% angle-and-bias Kalman filter during a 30-second star tracker outage.
% All data are synthetic. Angles remain on a continuous, unwrapped branch,
% so the filter can compute angle residuals by direct subtraction.
% Run this script in MATLAB R2016b or newer. Base MATLAB only.
clear
close all
% Seed the random stream so every experiment can be reproduced.
rng(17, 'twister')

%% 1. Simulation clock and sensor noise
% The 0.01 s time step is the gyro sample period (100 Hz).
% The time vector includes both endpoints and uses a column layout.
dt = 0.01;
t = (0:dt:120)';
n = numel(t);
% The first missing star tracker frame is at 45 s. Updates resume at 75 s.
outage = t >= 45 & t < 75;
% Schedule a tracker frame every 50 gyro samples (2 Hz), starting at t = 0.
trackerSlot = mod((0:n-1)', 50) == 0;  % 2 Hz, gyro at 100 Hz
% The sensor standard deviations are per sample. qBias is a variance
% growth rate and must be multiplied by dt to obtain per-step variance.
sigmaGyro = 0.05;                     % deg/s per gyro sample
sigmaStar = 0.02;                     % deg per tracker measurement
qBias = 2e-7;                         % (deg/s)^2/s

%% 2. Generate truth and sensor measurements
% Two sinusoids create a varying angular rate for the pointing exercise.
% The estimator only receives gyro and star tracker measurements.
rate = 0.7*sin(2*pi*t/30) + 0.25*cos(2*pi*t/13);
% Hold rate(k) over [t(k), t(k+1)). Integrate the first n-1 samples
% and prepend the initial angle, 2 deg, to obtain n angle samples.
truthAngle = [2; 2 + cumsum(rate(1:end-1)*dt)];
% Hold the current bias over each interval, then apply an independent
% random-walk increment with variance qBias*dt at the end of the step.
truthBias = [0.08; 0.08 + cumsum(sqrt(qBias*dt)*randn(n-1,1))];
% The gyro measures rate plus bias and white noise. A constant bias
% produces approximately linear angle drift when the rate is integrated.
gyro = rate + truthBias + sigmaGyro*randn(n,1);
% Store the sparse tracker frames on the gyro time grid. NaN marks a
% missing measurement, both between frames and during the outage.
star = nan(n,1);
star(trackerSlot) = truthAngle(trackerSlot) + ...
    sigmaStar*randn(nnz(trackerSlot),1);
% Remove any scheduled frames inside the simulated outage.
star(outage) = NaN;
assert(~any(isfinite(star(outage))))

%% 3. Specify the discrete Kalman filter model
% State x = [theta; b], with theta in deg and gyro bias b in deg/s.
% theta(k+1) = theta(k) + dt*(gyro(k)-b(k)) + angle process noise.
% Bias follows a random walk. The tracker measures theta directly.
% Start with a zero-mean prior. The t=0 tracker sample enters exactly
% once, through the measurement update inside runFilter.
x0 = [0; 0];
% Square the initial standard deviations to form the diagonal covariance.
% The first entry is in deg^2 and the second is in (deg/s)^2.
P0 = diag([5^2, 0.15^2]);
% The -dt term subtracts the estimated bias from gyro-driven propagation.
% This same coupling creates angle-bias cross-covariance during prediction.
F = [1, -dt; 0, 1];
% Convert the gyro rate input to an angle increment.
B = [dt; 0];
% The tracker observes angle. Bias becomes observable over multiple
% frame times because a bias error accumulates into angle error.
H = [1, 0];
% Q is the per-step process covariance. Gyro white noise is specified
% per sample, so its angle variance is (sigmaGyro*dt)^2. The random walk
% adds qBias*dt to bias variance. The diagonal form matches this discrete
% model, which injects the bias increment at the end of the interval.
Q = diag([(sigmaGyro*dt)^2, qBias*dt]);
% R is the variance of a single tracker angle measurement, in deg^2.
R = sigmaStar^2;

%% 4. Run three estimators on the same sensor data
% Nominal filter: estimate both angle and bias.
nominal = runFilter(gyro, star, F, B, H, Q, R, x0, P0);
% Angle-only filter: use the same tracker updates with a scalar state.
% Comparing this baseline with nominal isolates the effect of modeling bias.
noBias = runFilter(gyro, star, 1, dt, 1, Q(1,1), R, 0, P0(1,1));
% Fair gyro-only comparison: same initial angle update as nominal.
gyroOnly = [nominal.x(1,1); nominal.x(1,1) + cumsum(dt*gyro(1:end-1))];

%% 5. Inject one tuning or timing issue per run
% Keep the true trajectory and original noise samples fixed for comparison.
% Keep measurements and truth fixed across all tuning runs.
% Underestimate the bias random-walk variance by a factor of 1000.
% The filter will tend to adapt more slowly to actual bias changes.
% Elementwise multiplication leaves Q(1,1) unchanged for this diagonal Q.
slowBias = runFilter(gyro, star, F, B, H, Q.*diag([1, 0.001]), R, x0, P0);
% Underestimate tracker measurement variance by a factor of 100.
% Look for larger estimate jumps or elevated NIS, a sign that the
% predicted innovation variance may be too small.
trustStar = runFilter(gyro, star, F, B, H, Q, R/100, x0, P0);
% Use an old tracker frame at the current timestamp. Within each
% contiguous run of valid frames this introduces a 0.5 s time error.
starLate = star;  % One tracker frame late after the first frame of each segment
valid = find(isfinite(star));
% Consecutive valid frames are 50 gyro samples apart within a segment.
contiguous = diff(valid) == 50;
% For each contiguous frame pair, write the earlier original measurement
% at the later timestamp. Preserve the first frame of every segment,
% including the first frame after the outage. Read from the original star
% vector to avoid propagating an already delayed measurement.
starLate(valid([false; contiguous])) = star(valid([contiguous; false]));
late = runFilter(gyro, starLate, F, B, H, Q, R, x0, P0);

%% 6. Automatic checks
% The observability matrix [H; H*F] has rows [1, 0] and [1, -dt].
% The actual 0.5 s tracker spacing uses H*F^50 and also gives rank two.
assert(rank([H; H*F]) == 2)
% There should be no measurement innovation during the outage.
assert(all(isnan(nominal.nis(outage))))
% For this nominal run, angle variance grows while there are no tracker
% updates. Allow a small tolerance for floating-point roundoff.
assert(all(diff(nominal.varAngle(outage)) >= -1e-13))
% State estimates must remain finite and recorded variances nonnegative.
assert(all(nominal.varAngle >= 0) && all(isfinite(nominal.x(:))))
assert(all(nominal.varBias >= 0))
% Locate the first restored tracker update and verify that the posterior
% angle variance drops below its value at the preceding sample.
edge = find(t >= 75, 1);
assert(nominal.varAngle(edge) < nominal.varAngle(edge-1))

%% 7. Compare error and consistency metrics
% Report windowed RMS angle errors, signed error at the end of the outage,
% and mean pre-outage normalized innovation squared (NIS).
models = {nominal, noBias, slowBias, trustStar, late};
names = {'Nominal KF', 'Angle-only KF', 'Small Qbias', ...
         'Small R', 'Late tracker'};
fprintf('%-19s %11s %11s %11s %12s %11s\n', ...
    'Estimator', 'Pre RMS', 'Gap RMS', 'Post RMS', 'Gap end err', 'Mean NIS');
% Gyro-only integration has no innovation history.
printMetrics('Gyro only', gyroOnly-truthAngle, nan(n,1), t);
for k = 1:numel(models)
    % Transpose the angle row so it aligns with the truth column vector.
    printMetrics(names{k}, models{k}.x(1,:)'-truthAngle, models{k}.nis, t);
end
% Compare the last available bias estimate during the gap with truth.
fprintf('Angles in deg. Gap-end bias estimate/truth: %.4f / %.4f deg/s\n', ...
    nominal.x(2,edge-1), truthBias(edge-1));

%% 8. Plot attitude, dropout error, and bias
% Include time before and after the gap to show convergence and recovery.
gapView = t >= 35 & t <= 90;
err = nominal.x(1,:)'-truthAngle;
% Convert posterior angle variance to a three-standard-deviation envelope.
% An individual realization can fall outside this statistical envelope.
bound = 3*sqrt(nominal.varAngle);
figure('Name','Satellite attitude estimator');
% Plot the sparse tracker measurements; MATLAB skips missing NaN values.
subplot(3,1,1)
plot(t, truthAngle, 'r', t, nominal.x(1,:), 'b', t, star, '.')
ylabel('Angle (deg)')
legend('Truth','Fused estimate','Tracker','Location','best')
grid on
% Compare angle errors through the outage with the fused filter's bounds.
subplot(3,1,2)
plot(t(gapView), err(gapView), 'b', ...
     t(gapView), noBias.x(1,gapView)'-truthAngle(gapView), 'm', ...
     t(gapView), gyroOnly(gapView)-truthAngle(gapView), 'r', ...
     t(gapView), bound(gapView), 'k--', ...
     t(gapView), -bound(gapView), 'k--')
ylabel('Error (deg)')
legend('Fused','Angle-only KF','Gyro only','Fused 3 sigma', ...
       'Location','best')
grid on
% Without tracker updates, the predicted bias estimate holds its previous
% value. The simulated true bias can still change during that period.
subplot(3,1,3)
plot(t, truthBias, 'k', t, nominal.x(2,:), 'b', t, slowBias.x(2,:), 'm')
ylabel('Bias (deg/s)')
xlabel('Time (s)')
legend('Truth','Fused estimate','Small Qbias','Location','best')
grid on

%% 9. Plot innovation diagnostics
% Timing errors can produce signed innovations correlated with motion.
figure('Name','Innovation diagnostics');
subplot(2,1,1)
plot(t, nominal.normInnov, 'b.', t, late.normInnov, 'm.')
ylabel('Normalized innovation')
legend('Nominal','Late tracker','Location','best')
grid on
% Scalar NIS is the squared normalized innovation. For a consistent
% Gaussian scalar measurement, the 95th percentile is about 3.84.
% Occasional crossings are expected. Persistent excess can warrant a
% check of noise covariance, timestamps, outliers, or model assumptions.
subplot(2,1,2)
plot(t, nominal.nis, 'b.', t, trustStar.nis, 'r.')
hold on
plot([t(1), t(end)], [3.8415, 3.8415], 'k--')
xlabel('Time (s)')
ylabel('NIS')
legend('Nominal','Small R','95% single-sample threshold','Location','best')
grid on

%% Local functions
function result = runFilter(gyro, tracker, F, B, H, Q, R, x, P)
    % Linear KF with sparse scalar angle measurements. Works with either
    % one state (angle) or two states (angle and gyro bias).
    n = numel(gyro);
    nx = numel(x);
    % Store one state vector per column and one diagnostic value per sample.
    % Unavailable diagnostics keep their NaN initialization.
    result.x = zeros(nx,n);
    result.varAngle = zeros(n,1);
    result.varBias = nan(n,1);
    result.nis = nan(n,1);
    result.normInnov = nan(n,1);
    identity = eye(nx);
    for k = 1:n
        % Predict from t(k-1) to t(k) using gyro(k-1), the input for that
        % interval. At k=1 no previous interval exists: use the prior.
        if k > 1
            x = F*x + B*gyro(k-1);
            P = F*P*F' + Q;
        end
        % Update only when a finite tracker measurement exists at t(k).
        if isfinite(tracker(k))
            % Innovation: current measurement minus the predicted angle.
            innovation = tracker(k) - H*x;
            % S accounts for both predicted angle variance and tracker noise.
            S = H*P*H' + R;
            % S is scalar. In the two-state case, the bias gain can be
            % nonzero even though H observes only angle. The bias gain
            % comes from the predicted angle-bias cross-covariance.
            K = P*H'/S;
            x = x + K*innovation;
            % Joseph form helps preserve covariance properties numerically.
            A = identity - K*H;
            P = A*P*A' + K*R*K';     % Joseph covariance update
            % Compute both diagnostics from the pre-update innovation and S.
            result.nis(k) = innovation^2/S;
            result.normInnov(k) = innovation/sqrt(S);
        end
        % Remove roundoff asymmetry, then save the posterior when a frame
        % arrived or the prediction when there was no measurement.
        P = (P+P')/2;
        result.x(:,k) = x;
        result.varAngle(k) = P(1,1);
        % The angle-only baseline has no bias covariance to store.
        if nx > 1
            result.varBias(k) = P(2,2);
        end
    end
end

%% Local function: summarize the three evaluation windows
function printMetrics(name, err, nis, t)
    % RMS retains the angle units and includes both bias and variation.
    rmsWindow = @(window) sqrt(mean(err(window).^2));
    % Skip the initial 15 s when evaluating pre-outage performance.
    pre = t >= 15 & t < 45;
    gap = t >= 45 & t < 75;
    post = t >= 75 & t <= 90;
    % Use only actual updates in this window. For gyro-only integration
    % the input list is empty and mean returns NaN.
    preNis = nis(pre & isfinite(nis));
    % The last gap error retains its sign for diagnosing drift direction.
    fprintf('%-19s %11.4f %11.4f %11.4f %12.4f %11.3f\n', ...
        name, rmsWindow(pre), rmsWindow(gap), rmsWindow(post), ...
        err(find(gap,1,'last')), mean(preNis));
end
