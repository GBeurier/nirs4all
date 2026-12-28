function words = get_keyword_registry()
%GET_KEYWORD_REGISTRY The words of the recipe language: a struct array with name, place, status and text.
words = nirs4all.internal.call('get_keyword_registry', struct());
end
