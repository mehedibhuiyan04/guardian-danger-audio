function names = clip_names()
% File names of the 19,339 clips, in the row order of the feature matrix.
here = fileparts(mfilename('fullpath'));
T = readtable(fullfile(here, '..', 'splits', 'clips.csv'), 'TextType', 'char', 'Delimiter', ',');
names = T.file_name;
end
