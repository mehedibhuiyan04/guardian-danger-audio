function P = repo_paths()
% Folders used by the scripts. Put the generated .mat files into data/.
P.here = fileparts(mfilename('fullpath'));
P.fd   = fullfile(P.here, '..', 'data');      % input and intermediate .mat files
P.out  = fullfile(P.here, '..', 'output');    % results of the scripts
if ~isfolder(P.fd),  mkdir(P.fd);  end
if ~isfolder(P.out), mkdir(P.out); end
addpath(P.here);
end
