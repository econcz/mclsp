function o = opts_(defaults, args, fname)
% OPTS_ Parse name-value pairs into a struct of options with defaults.
%   o = opts_(defaults, args, fname): `defaults` is a struct of the known
%   options; `args` a cell array of name-value pairs (names are matched
%   exactly, else case-insensitively if unique: 'm' and 'M' differ); an
%   unknown name is an error of `fname`.
o = defaults;
if mod(numel(args), 2) ~= 0
    error('mclsp:input', '%s: options must be name-value pairs.', fname);
end
names = fieldnames(defaults);
for k = 1:2:numel(args)
    name = args{k};
    if ~ischar(name)
        error('mclsp:input', '%s: option names must be strings.', fname);
    end
    hit = find(strcmp(names, name), 1);                % exact (M vs m)
    if isempty(hit)
        hit = find(strcmpi(names, name));
        if numel(hit) ~= 1, hit = []; end
    end
    if isempty(hit)
        error('mclsp:input', '%s: unknown option ''%s''.', fname, name);
    end
    o.(names{hit}) = args{k + 1};
end
end
% an extra line to even the total number
